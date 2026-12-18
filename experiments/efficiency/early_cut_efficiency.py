"""Early-cut EFFICIENCY: real KV-cache memory + latency per cut layer.

Measures the FAITHFUL layer-split cost of the mid-prefill early cut:
    layers[0:L] process mK tokens  ->  cut to K  ->  layers[L:] process K tokens
with use_cache=True so the real KV cache is allocated (KV is the dominant memory for
long audio). This is what the quality harness (early_cut_validate.py, use_cache=False)
could NOT measure.

Efficiency only: token COUNTS drive latency + memory, not which tokens, so we use a
dummy keep set (first K). No predictor / no output_attentions -> works at 40-min lengths
where the N^2 attention of a quality run is infeasible.

Configs per run:
    full (N)        : all layers on N
    mK no-cut       : all layers on mK              (= Stage-1 shortlist, no Stage-2)
    enc-only (K)    : all layers on K               (= Stage-1 only, query-blind ablation)
    early-cut L     : layers[0:L] on mK, layers[L:] on K   (the real Stage-2 cut)

Selfcheck: manual full(mK) peak/time must match a real thinker(mK) forward (within tol).

Tab. I.3 (our time to first token, the cut at layer 2; Qwen 30B: --arch qwen3 --frac 0.20 --r1 0.65):
  python early_cut_efficiency.py --arch qwen2_5 --model_id "$AA_M3B" --sec 300 --frac 0.10 --r1 0.50 --L_cuts 2 --time_encoder
"""
from __future__ import annotations
import os, sys, json, argparse
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker, span

RESULTS_DIR = os.environ.get("RESULTS_DIR", "./results")


def get_core(thinker):
    core = thinker.model
    layers = getattr(core, 'layers', None)
    if layers is None and hasattr(core, 'model'):
        core = core.model; layers = core.layers
    return core, layers, getattr(core, 'norm', None)


def get_rope(core):
    """Return a fn (hidden, pos_ids)->(cos,sin) using the model's own rotary embedding."""
    rot = getattr(core, 'rotary_emb', None)
    if rot is None:
        raise RuntimeError("no core.rotary_emb; need arch-specific RoPE")
    def f(hidden, pos_ids):
        return rot(hidden, pos_ids)
    return f


_EFF_WAV = {}                      # sec -> the exact waveform the sequence was built from


def _efficiency_wav(sec):
    return _EFF_WAV[sec]


def build_long_audio_seq(proc, thinker, audio_tok, arch, sec, device):
    """Load a long TEDLIUM clip, return (prefix_emb, enc_audio, trailing_emb, s)."""
    import io, os, glob, soundfile as sf, pyarrow.parquet as pq
    from data_mmsu import _resample
    import config as C
    # Any long clip works: token counts drive latency, not which tokens, and anything shorter than `sec`
    # is tiled below. The default is the first TEDLIUM talk ($AA_TEDLIUM).
    src = os.environ.get("AA_LONGAUDIO", os.environ.get("AA_TEDLIUM", ""))
    hits = sorted(glob.glob(src))
    if not hits:
        raise FileNotFoundError(f"AA_LONGAUDIO matched nothing: {src}")
    f = hits[0]
    if f.lower().endswith((".wav", ".flac", ".mp3", ".ogg")):
        wav, sr = sf.read(f)
    else:
        au = next(pq.ParquetFile(f).iter_batches(batch_size=1, columns=["audio"])).to_pydict()["audio"][0]
        wav, sr = sf.read(io.BytesIO(au["bytes"]))
    wav = np.asarray(wav, np.float32)
    if wav.ndim > 1: wav = wav.mean(1)
    wav = _resample(wav, sr)
    need = sec * C.TARGET_SR
    wav = wav[:need] if len(wav) >= need else np.tile(wav, int(np.ceil(need / len(wav))))[:need]
    _EFF_WAV[sec] = wav
    embed = thinker.get_input_embeddings()
    if arch == 'qwen3':
        fe = proc.feature_extractor(wav, sampling_rate=16000, padding=True, truncation=False,
                                    max_length=len(wav), return_attention_mask=True, return_tensors='pt')
        infeat = fe['input_features'].to(device, torch.bfloat16); fmask = fe['attention_mask'].to(device)
        enc = thinker.get_audio_features(infeat, feature_attention_mask=fmask)
        pre = proc.tokenizer("<|im_start|>user\n", return_tensors='pt').input_ids.to(device)[0]
        post = proc.tokenizer("\nTranscribe the audio.<|im_end|>\n<|im_start|>assistant\n",
                              return_tensors='pt').input_ids.to(device)[0]
        return embed(pre), enc, embed(post), pre.shape[0]
    SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
           "perceiving auditory and visual inputs, as well as generating text and speech.")
    conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "audio", "audio": wav},
                                         {"type": "text", "text": "Transcribe the audio."}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)

    # Chunked encoding. A single processor call truncates at the extractor's own window
    # (WhisperFeatureExtractor, chunk_length=300 -> 5 min), so `--sec 600` and `--sec 1200` both
    # came back as N = 7,500 and the curve could not be extended past 5 minutes. Feeding one window
    # at a time and concatenating is what makes longer audio audible at all; it is the same recipe
    # `longaudio_qa.py` uses, and it is the only difference from the single-call path.
    win = getattr(getattr(proc, "feature_extractor", None), "n_samples", None) or int(300 * 16000)
    encs = []
    for s0 in range(0, len(wav), win):
        seg = wav[s0:s0 + win]
        if len(seg) < 16000:                       # a sub-second tail encodes to nothing useful
            break
        f = proc(text="x", audio=[seg], sampling_rate=16000, return_tensors='pt')
        f = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in f.items()}
        e_ = thinker.get_audio_features(f['input_features'],
                                        feature_attention_mask=f.get('feature_attention_mask'))
        encs.append(e_.reshape(-1, e_.shape[-1]) if e_.dim() == 3 else e_)
    enc = torch.cat(encs, 0)

    # The text template is length-independent, so take the prefix/trailing embeddings from a short
    # single-window call rather than from one that would have truncated the audio anyway.
    short = wav[:win]
    inp = proc(text=text, audio=[short], sampling_rate=16000, return_tensors='pt')
    inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
    ids = inp['input_ids'][0]; s, e = span(ids, audio_tok)
    embeds = embed(ids)
    return embeds[:s], enc, embeds[e:], s


@torch.no_grad()
def manual_prefill(layers, rope, prefix, audio, trailing, L, keep_audio, device):
    """layers[0:L] on the full audio, then layers[L:] on keep_audio survivors. use_cache.
    keep_audio=None -> no cut (all layers on full audio). Returns nothing (for timing/mem)."""
    from transformers.cache_utils import DynamicCache
    cache = DynamicCache()
    s = prefix.shape[0]
    seq = torch.cat([prefix, audio, trailing], 0).unsqueeze(0)        # [1, S, d]
    S = seq.shape[1]

    def pos3(idx_1d):                                                 # M-RoPE: (3, 1, n) plain values
        return idx_1d.view(1, 1, -1).expand(3, 1, -1)

    full_pos = torch.arange(S, device=device)
    cos, sin = rope(seq, pos3(full_pos))
    cp = torch.arange(S, device=device)
    hidden = seq
    Lstop = L if keep_audio is not None else len(layers)
    for i in range(Lstop):
        out = layers[i](hidden, attention_mask=None, position_ids=None, past_key_value=cache,
                        use_cache=True, cache_position=cp, position_embeddings=(cos, sin))
        hidden = out[0] if isinstance(out, tuple) else out
    if keep_audio is None:
        return
    # cut: keep prefix + survivor audio + trailing  (positions in the ORIGINAL seq)
    na = audio.shape[0]
    keep = list(range(s)) + [s + j for j in keep_audio] + list(range(s + na, S))
    keep_t = torch.as_tensor(keep, device=device, dtype=torch.long)
    hidden = hidden.index_select(1, keep_t)
    cos2, sin2 = rope(hidden, pos3(keep_t))                          # original positions -> RoPE
    cp2 = torch.arange(hidden.shape[1], device=device)               # fresh into empty layers-L cache
    for i in range(L, len(layers)):
        out = layers[i](hidden, attention_mask=None, position_ids=None, past_key_value=cache,
                        use_cache=True, cache_position=cp2, position_embeddings=(cos2, sin2))
        hidden = out[0] if isinstance(out, tuple) else out


def time_encoder(proc, thinker, arch, sec, device, iters=3):
    """What the audio encoder costs for `sec` seconds of audio, on the same GPU, in the same run.

    The encoder is a fixed cost that every method pays, and it is part of any end-to-end ratio
    (Tab. I.3 adds it to the compressed prefill). `build_long_audio_seq` calls `get_audio_features`
    outside any timer, so it is timed here.

    Timed the way a user pays it: feature extraction (CPU mel) and the encoder forward (GPU), over
    **every** window, since long audio is encoded window by window. Both are reported separately so
    the GPU-only figure can be compared like-for-like against the GPU prefill numbers.
    """
    import time
    wav = _efficiency_wav(sec)

    # Mirror build_long_audio_seq's two branches exactly. Getting this wrong is not a slow number,
    # it is a crash or a different model: qwen3 takes one un-chunked call and needs its features in
    # bf16 (`Input type (float) and bias type (BFloat16)` otherwise), while qwen2_5 is chunked at the
    # extractor's 300 s window and takes float features.
    if arch == 'qwen3':
        def featext():
            fe = proc.feature_extractor(wav, sampling_rate=16000, padding=True, truncation=False,
                                        max_length=len(wav), return_attention_mask=True,
                                        return_tensors='pt')
            return [{'input_features': fe['input_features'].to(device, torch.bfloat16),
                     'feature_attention_mask': fe['attention_mask'].to(device)}]
        n_win = 1
    else:
        win = getattr(getattr(proc, "feature_extractor", None), "n_samples", None) or int(300 * 16000)
        segs = [wav[i:i + win] for i in range(0, len(wav), win)]
        segs = [x for x in segs if len(x) >= 16000]
        n_win = len(segs)

        def featext():
            out = []
            for g in segs:
                f = proc(text="x", audio=[g], sampling_rate=16000, return_tensors='pt')
                out.append({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in f.items()})
            return out

    feats = featext()

    def encode():
        for f in feats:
            thinker.get_audio_features(f['input_features'],
                                       feature_attention_mask=f.get('feature_attention_mask'))

    for _ in range(1):
        encode()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        encode()
    en.record(); torch.cuda.synchronize()
    enc_ms = st.elapsed_time(en) / iters

    t0 = time.perf_counter(); featext(); fe_ms = (time.perf_counter() - t0) * 1000.0
    return {'encoder_ms': enc_ms, 'featext_ms': fe_ms, 'n_windows': n_win}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', required=True)
    p.add_argument('--arch', default='qwen2_5', choices=['qwen2_5', 'qwen3'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--sec', type=int, default=300)
    p.add_argument('--frac', type=float, default=0.1)
    p.add_argument('--mult', type=int, default=4)
    p.add_argument('--r1', type=float, default=None, help='shortlist keep; overrides --mult')
    p.add_argument('--L_cuts', default='2,8')
    p.add_argument('--iters', type=int, default=3)
    p.add_argument('--selfcheck', action='store_true')
    p.add_argument('--time_encoder', action='store_true',
                   help='also time the audio encoder, so an end-to-end ratio exists')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    L_cuts = [int(x) for x in a.L_cuts.split(',')]

    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, a.device, attn='sdpa')
    core, layers, norm = get_core(thinker)
    rope = get_rope(core)
    nlayers = len(layers)
    print(f"arch={a.arch} layers={nlayers}", flush=True)

    prefix, enc, trailing, s = build_long_audio_seq(proc, thinker, audio_tok, a.arch, a.sec, a.device)
    N = enc.shape[0]
    # mK = mult*K with integer mult cannot express the deployed r1/r2 pairs: .50/.20 needs
    # mult 2.5. --r1 sets the shortlist directly so a curve can be measured at the point the paper
    # actually deploys, instead of at the nearest ratio the multiplier happens to allow.
    K = max(1, int(N * a.frac))
    mK = min(N, int(N * a.r1)) if a.r1 else min(N, a.mult * K)
    print(f"N={N}, mK={mK}, K={K}, prefix={s}, trailing={trailing.shape[0]}", flush=True)

    def cuda_time(fn, iters, warmup=1):
        for _ in range(warmup): fn()
        torch.cuda.synchronize()
        st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters): fn()
        en.record(); torch.cuda.synchronize()
        return st.elapsed_time(en) / iters

    def measure(name, fn):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ms = cuda_time(fn, a.iters)
        mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"  {name:22s} {ms:9.1f} ms   {mem:7.2f} GB", flush=True)
        return {'config': name, 'prefill_ms': ms, 'peak_GB': mem}

    # selfcheck: manual full(mK) ~ real thinker(mK)
    if a.selfcheck:
        seq_mK = torch.cat([prefix, enc[:mK], trailing], 0).unsqueeze(0)
        am = torch.ones(seq_mK.shape[:2], dtype=torch.long, device=a.device)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            thinker(inputs_embeds=seq_mK, attention_mask=am, use_cache=True, return_dict=True)
        real = torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        manual_prefill(layers, rope, prefix, enc[:mK], trailing, nlayers, None, a.device)
        man = torch.cuda.max_memory_allocated() / 1e9
        rel = abs(man - real) / max(real, 1e-6)
        print(f"[selfcheck] manual full(mK) {man:.2f}GB vs real {real:.2f}GB  rel={rel:.2%}", flush=True)
        assert rel < 0.20, f"manual prefill memory off by {rel:.0%}; fix before trusting numbers"

    rows = []
    rows.append(measure('full (N)',     lambda: manual_prefill(layers, rope, prefix, enc[:N],  trailing, nlayers, None, a.device)))
    rows.append(measure('mK no-cut',    lambda: manual_prefill(layers, rope, prefix, enc[:mK], trailing, nlayers, None, a.device)))
    rows.append(measure('enc-only (K)', lambda: manual_prefill(layers, rope, prefix, enc[:K],  trailing, nlayers, None, a.device)))
    keep = list(range(K))                                            # dummy survivors (cost-equivalent)
    for L in L_cuts:
        if 1 <= L < nlayers:
            rows.append(measure(f'early-cut L{L}',
                                lambda L=L: manual_prefill(layers, rope, prefix, enc[:mK], trailing, L, keep, a.device)))

    # analytical KV (token-layers) for cross-check / table
    def kv_tl(L): return L * mK + (nlayers - L) * K
    print(f"\nanalytical KV (token-layers): full={nlayers*N}  mK={nlayers*mK}  encOnly={nlayers*K}")
    for L in L_cuts:
        if 1 <= L < nlayers:
            print(f"  early-cut L{L}: {kv_tl(L)}  ({kv_tl(L)/(nlayers*N):.1%} of full, {kv_tl(L)/(nlayers*mK):.1%} of mK)")

    enc_cost = None
    if a.time_encoder:
        enc_cost = time_encoder(proc, thinker, a.arch, a.sec, a.device, iters=a.iters)
        full_ms = rows[0]['prefill_ms']
        ours_ms = next((r['prefill_ms'] for r in rows if r['config'].startswith('early-cut')), None)
        e = enc_cost['encoder_ms']
        print(f"\nencoder: {e:.1f} ms over {enc_cost['n_windows']} window(s)"
              f"   (feature extraction {enc_cost['featext_ms']:.1f} ms, CPU)")
        print(f"  thinker-only speedup      {full_ms/ours_ms:.2f}x   ({full_ms:.1f} -> {ours_ms:.1f} ms)")
        if ours_ms:
            print(f"  end-to-end (enc+prefill)  {(e+full_ms)/(e+ours_ms):.2f}x"
                  f"   ({e+full_ms:.1f} -> {e+ours_ms:.1f} ms)")
            enc_cost['thinker_only_speedup'] = full_ms / ours_ms
            enc_cost['end_to_end_speedup'] = (e + full_ms) / (e + ours_ms)

    out = {'arch': a.arch, 'sec': a.sec, 'N': N, 'mK': mK, 'K': K, 'nlayers': nlayers,
           'frac': a.frac, 'mult': a.mult, 'r1': mK / N, 'r2': K / N, 'rows': rows,
           'encoder': enc_cost,
           'kv_token_layers': {f'L{L}': kv_tl(L) for L in L_cuts if 1 <= L < nlayers}}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fn = a.out or f"{RESULTS_DIR}/early_cut_eff_{a.arch}_{a.sec}s.json"
    json.dump(out, open(fn, 'w'), indent=2)
    print(f"\nsaved {fn}")


if __name__ == '__main__':
    main()
