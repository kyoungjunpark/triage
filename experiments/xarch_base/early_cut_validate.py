"""Faithful mid-prefill early-cut validation (the REAL Stage-2 architecture).

Motivation
----------
A proxy evaluation (`eval_idx`) picks the final K tokens, then runs those K *fresh* through
the full 36-layer thinker. That is NOT the architecture we claim. The real pipeline is:

    Stage 1 (pre-thinker):  predictor scores N tokens -> keep top-mK shortlist
    Stage 2 (mid-prefill):  run mK through layers 1..L, read early observed attention,
                            combine with the Stage-1 prior, KEEP top-K, then continue
                            ONLY those K through layers L+1..36.

The difference matters: in the real pipeline the *dropped* mK-K tokens still shape the
survivors' representations during layers 1..L (they are in the attention context). The
`eval_idx` proxy throws that context away. This script measures the TRUE forward.

Method: capture-replay
----------------------
We cannot stop the public `thinker(...)` at layer L. So we:
  1. Register pre-hooks on every decoder layer to capture the exact (args, kwargs) each
     layer is called with (hidden_states, attention_mask, position_ids, position_embeddings,
     cache_position, ...). One real forward over the mK sequence fills the capture AND gives
     us per-layer attentions for the cut decision.
  2. To realize a cut at layer L: take the captured INPUT hidden states of layer L (= output
     of layer L-1, computed with the full mK context), slice it + all position/mask kwargs to
     the keep set, and manually replay layers[L:] on the pruned sequence -> norm -> lm_head.
  Because we *reuse* the model's own captured cos/sin/mask (just sliced to the survivors), we
  never re-implement RoPE/M-RoPE or the causal mask -> version robust.

A --selfcheck asserts that replaying ALL layers with keep=everything reproduces the official
logits (max-abs-diff tiny). If that fails, the capture-replay assumptions are wrong for this
transformers version and the numbers cannot be trusted -- fix before reading results.

Run (Qwen2.5-Omni-3B):
  python early_cut_validate.py --model_id $MODEL_DIR --device cuda --selfcheck
"""
from __future__ import annotations
import os, sys, json, argparse
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker
from evict_common import span
from probe_learnability import ridge_fit, ridge_pred

RESULTS_DIR = os.environ.get("RESULTS_DIR", "./audio_attn/results")


# ----------------------------------------------------------------------------- helpers
SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
       "perceiving auditory and visual inputs, as well as generating text and speech.")
PROMPT = "Summarize what the speaker says."


def load_long_clips(min_dur, max_dur, max_samples=None):
    """Public long-audio clips: consecutive max_dur-second windows cut from the TEDLIUM long-form
    talks (AA_TEDLIUM, else the default parquet under ./audio_attn/data/benchmarks). Windows
    shorter than min_dur are dropped. Returns objects with an `.audio` float32 array at 16 kHz."""
    import io, glob, types, soundfile as sf, pyarrow.parquet as pq
    from data_mmsu import _resample
    import config as C
    f = os.environ.get("AA_TEDLIUM") or \
        sorted(glob.glob("./audio_attn/data/benchmarks/tedlium_long/data/test*.parquet"))[0]
    win, lo = int(max_dur * C.TARGET_SR), int(min_dur * C.TARGET_SR)
    recs = []
    for batch in pq.ParquetFile(f).iter_batches(batch_size=1, columns=["audio"]):
        au = batch.to_pydict()["audio"][0]
        wav, sr = sf.read(io.BytesIO(au["bytes"])); wav = np.asarray(wav, np.float32)
        if wav.ndim > 1: wav = wav.mean(1)
        wav = _resample(wav, sr)
        for st in range(0, len(wav), win):
            seg = wav[st:st + win]
            if len(seg) >= lo:
                recs.append(types.SimpleNamespace(audio=seg))
            if max_samples and len(recs) >= max_samples:
                return recs
    return recs


def build(proc, rec, device):
    conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "audio", "audio": rec.audio},
                                         {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    inputs = proc(text=text, audio=[rec.audio], sampling_rate=16000, return_tensors='pt')
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


@torch.no_grad()
def gen_response(thinker, inputs, G):
    T = inputs['input_ids'].shape[1]
    out = thinker.generate(**inputs, max_new_tokens=G, do_sample=False, num_beams=1)
    return out[:, T:]


def kl_last(s_log, t_log):
    s = torch.log_softmax(s_log.float(), -1); t = torch.softmax(t_log.float(), -1)
    return float(torch.nn.functional.kl_div(s, t, reduction='batchmean').item())


@torch.no_grad()
def make_R(thinker, proc, rec, device, G):
    """Append the model's own greedy response so g/teacher are computed over a real answer."""
    inp = build(proc, rec, device)
    gen = gen_response(thinker, inp, G)
    return {**inp, 'input_ids': torch.cat([inp['input_ids'], gen], 1),
            'attention_mask': torch.cat([inp['attention_mask'], torch.ones_like(gen)], 1)}


def pct_rank(x):
    return np.argsort(np.argsort(x)).astype(float) / max(len(x) - 1, 1)


def get_core(thinker):
    """Locate decoder layer stack, final norm, and lm_head across arches."""
    core = thinker.model
    # some wrappers nest one more level
    layers = getattr(core, 'layers', None)
    if layers is None and hasattr(core, 'model'):
        core = core.model
        layers = core.layers
    norm = getattr(core, 'norm', None)
    lm_head = getattr(thinker, 'lm_head', None) or thinker.get_output_embeddings()
    return core, layers, norm, lm_head


def _slice_seq_axis(t, keep_t, S):
    """Index every axis of tensor t whose size == S by keep_t (handles 4D causal mask: 2 axes).

    NOTE: size-matching is ambiguous when a non-sequence axis (e.g. head_dim=128) happens to
    equal the sequence length S. Use _slice_kwarg (key-aware) for the position/mask kwargs;
    this size-matching helper is retained only for unknown positional extras."""
    if not torch.is_tensor(t):
        return t
    out = t
    for ax in range(out.dim()):
        if out.shape[ax] == S:
            out = out.index_select(ax, keep_t)
    return out


def _slice_kwarg(k, v, keep_t, S):
    """Key-aware slicing of a captured decoder-layer kwarg to the kept-token set.

    Slices ONLY the true sequence axes for each known kwarg, so a head_dim (or n_heads) axis
    that coincidentally equals S is never mis-sliced (the qwen3 MoE M-RoPE cos/sin are
    (b, seq, head_dim); when seq==head_dim a size-match would corrupt them):
      attention_mask       (b,1,seq,seq) / (b,h,seq,seq)  -> slice last two axes
      position_ids         (b,seq) or (seq,)              -> slice last axis
      cache_position       (seq,)                          -> slice axis 0
      position_embeddings  (cos,sin) each (b,seq,hd) or (b,h,seq,hd) -> slice the seq axis (dim -2)
    Falls back to size-matching for anything unrecognized."""
    if not torch.is_tensor(v):
        return v
    if k == 'attention_mask':
        out = v
        for ax in (v.dim() - 2, v.dim() - 1):
            if out.shape[ax] == S:
                out = out.index_select(ax, keep_t)
        return out
    if k in ('position_ids', 'text_position_ids'):
        ax = v.dim() - 1
        return v.index_select(ax, keep_t) if v.shape[ax] == S else v
    if k == 'cache_position':
        return v.index_select(0, keep_t) if v.shape[0] == S else v
    return _slice_seq_axis(v, keep_t, S)


def _slice_posemb(x, keep_t, S):
    """Slice a rotary cos/sin tensor on its sequence axis only (dim -2), never head_dim."""
    if not torch.is_tensor(x):
        return x
    ax = x.dim() - 2
    return x.index_select(ax, keep_t) if x.shape[ax] == S else x


def prune_kwargs(kwargs, keep_t, S):
    """Return a copy of captured layer kwargs with every sequence-length axis sliced to keep."""
    new = {}
    for k, v in kwargs.items():
        if k == 'position_embeddings' and isinstance(v, tuple):
            new[k] = tuple(_slice_posemb(x, keep_t, S) for x in v)
        elif k in ('past_key_value', 'past_key_values'):
            new[k] = None
        elif k == 'output_attentions':
            new[k] = False
        elif k in ('output_router_logits',):
            new[k] = False
        elif k == 'use_cache':
            new[k] = False
        else:
            new[k] = _slice_kwarg(k, v, keep_t, S)
    return new


@torch.no_grad()
def replay_from_L(layers, norm, lm_head, cap_args, cap_kwargs, L, keep_idx, S, G):
    """Replay layers[L:] on the captured layer-L input, pruned to keep_idx. Return logits[-G:].

    S (the spliced sequence length) is taken from the CAPTURED hidden states, not the caller's
    arithmetic, so any audio-token-count drift between the caller's estimate and the real forward
    cannot desync the slicing."""
    base = cap_args[0] if cap_args else cap_kwargs['hidden_states']
    S = base.shape[1]                                           # ground-truth captured seq length
    keep_t = torch.as_tensor(keep_idx, device=base.device, dtype=torch.long)
    hidden = base.index_select(1, keep_t)                       # [1, K', d]
    # any extra positional args (some versions pass mask/pos positionally) -> prune too
    extra = [_slice_seq_axis(x, keep_t, S) for x in cap_args[1:]] if cap_args else []
    kw = prune_kwargs({k: v for k, v in cap_kwargs.items() if k != 'hidden_states'}, keep_t, S)
    for i in range(L, len(layers)):
        out = layers[i](hidden, *extra, **kw)
        hidden = out[0] if isinstance(out, tuple) else out
    hidden = norm(hidden)
    logits = lm_head(hidden[:, -G:, :])
    return logits[0]


# ----------------------------------------------------------------------------- capture
class LayerCapture:
    """Pre-hooks that record each layer's (args, kwargs) on the next forward."""
    def __init__(self, layers):
        self.layers = layers
        self.cap = {}
        self.handles = []

    def __enter__(self):
        def mk(i):
            def hook(mod, args, kwargs):
                self.cap[i] = (args, kwargs)
                return None
            return hook
        self.handles = [l.register_forward_pre_hook(mk(i), with_kwargs=True)
                        for i, l in enumerate(self.layers)]
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


# ----------------------------------------------------------------------------- quality exp
def run_quality(thinker, proc, audio_tok, device, recs_test, w, args):
    core, layers, norm, lm_head = get_core(thinker)
    nlayers = len(layers)
    G, g_last = args.gen_tokens, args.g_last
    L_cuts = [int(x) for x in args.L_cuts.split(',')]
    keep_fracs = [float(x) for x in args.keep_fracs.split(',')]
    alphas = [float(x) for x in args.alphas.split(',')]   # 0=pred-only, 1=obs-only, else blend
    mult = args.mult

    results = {}
    did_selfcheck = [False]

    def add(key, ag, kl):
        results.setdefault(key, {'agree': [], 'kl': []})
        results[key]['agree'].append(ag); results[key]['kl'].append(kl)

    for ri, rec in enumerate(recs_test):
        try:
            inpR = make_R(thinker, proc, rec, device, G)
            ids = inpR['input_ids'][0]; s, e = span(ids, audio_tok); N = e - s
            enc = thinker.get_audio_features(inpR['input_features'],
                                             feature_attention_mask=inpR.get('feature_attention_mask'))
            embeds = thinker.get_input_embeddings()(ids)
            sc_enc = ridge_pred(w, enc.float().cpu().numpy())

            # teacher: full audio, full depth
            seq_full = torch.cat([embeds[:s], enc, embeds[e:]], 0).unsqueeze(0)
            am_full = torch.ones(seq_full.shape[:2], dtype=torch.long, device=device)
            t_last = thinker(inputs_embeds=seq_full, attention_mask=am_full,
                             use_cache=False, return_dict=True).logits[0, -G:]
            t_arg = t_last.argmax(-1)

            def eval_logits(logits):
                return float((logits.argmax(-1) == t_arg).float().mean()), kl_last(logits, t_last)

            for frac in keep_fracs:
                K = max(1, int(N * frac)); mK = min(N, mult * K)
                idx1 = np.array(sorted(np.argsort(sc_enc)[-mK:].tolist()))   # Stage-1 shortlist
                S = s + mK + (ids.shape[0] - e)                              # spliced seq length

                # one capture forward over the mK sequence (decision attns + layer kwargs)
                seq_mK = torch.cat([embeds[:s], enc[idx1], embeds[e:]], 0).unsqueeze(0)
                am_mK = torch.ones(seq_mK.shape[:2], dtype=torch.long, device=device)
                with LayerCapture(layers) as capt:
                    out_mK = thinker(inputs_embeds=seq_mK, attention_mask=am_mK, use_cache=False,
                                     output_attentions=True, return_dict=True)
                cap = capt.cap

                # selfcheck once: replay ALL layers, keep everything -> must match official logits
                if args.selfcheck and not did_selfcheck[0]:
                    a0, k0 = cap[0]
                    full_keep = list(range(S))
                    lg = replay_from_L(layers, norm, lm_head, a0, k0, 0, full_keep, S, G)
                    off = out_mK.logits[0, -G:]
                    diff = (lg.float() - off.float()).abs().max().item()
                    print(f"[selfcheck] replay-vs-official max|Δlogit| = {diff:.4e}", flush=True)
                    assert diff < 1e-2, f"capture-replay mismatch ({diff}); fix before trusting numbers"
                    did_selfcheck[0] = True

                # per-layer cumulative observed g on the shortlist audio tokens
                g_cum = np.zeros((len(out_mK.attentions), mK))
                for l, att in enumerate(out_mK.attentions):
                    g_cum[l] = att[0, :, -g_last:, s:s + mK].sum(dim=(0, 1)).float().cpu().numpy()
                g_prefix = np.cumsum(g_cum, axis=0)
                rank_pred = pct_rank(sc_enc[idx1])

                prefix_idx = list(range(s))
                trailing_idx = list(range(s + mK, S))

                # ----- baselines (proxy eval, for reference vs prior work) -----
                # enc-only: Stage-1 top-K, run fresh (this is the ablation, query-blind)
                def eval_fresh(global_audio_local):
                    sel = enc[idx1[sorted(global_audio_local)]]
                    seq = torch.cat([embeds[:s], sel, embeds[e:]], 0).unsqueeze(0)
                    am = torch.ones(seq.shape[:2], dtype=torch.long, device=device)
                    lg = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False,
                                 return_dict=True).logits[0, -G:]
                    return eval_logits(lg)
                enc_topk_local = np.argsort(sc_enc[idx1])[-K:]
                add(f'encOnly_f{frac}', *eval_fresh(enc_topk_local))

                # full mK, no cut (faithful, depth=full on mK) -> upper bound for this shortlist
                add(f'mK_full_f{frac}', *eval_logits(out_mK.logits[0, -G:]))

                # ----- FAITHFUL early cut at each L, each selection rule -----
                for L in L_cuts:
                    if L < 1 or L >= nlayers:
                        continue
                    rank_obs = pct_rank(g_prefix[L - 1])
                    for alpha in alphas:
                        score = alpha * rank_obs + (1 - alpha) * rank_pred   # high = keep
                        sel_local = np.argsort(score)[-K:]                    # top-K audio (local)
                        keep = sorted(prefix_idx + [s + j for j in sel_local.tolist()] + trailing_idx)
                        a_L, k_L = cap[L]
                        lg = replay_from_L(layers, norm, lm_head, a_L, k_L, L, keep, S, G)
                        tag = {0.0: 'pred', 1.0: 'obs'}.get(alpha, f'blend{alpha:.1f}')
                        add(f'cut_L{L}_{tag}_f{frac}', *eval_logits(lg))

            if (ri + 1) % 5 == 0:
                print(f"  test {ri + 1}/{len(recs_test)} (N={N})", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue

    # report
    n = len(next(iter(results.values()))['agree'])
    print(f"\n==== FAITHFUL early-cut quality (n={n}, m={mult}) ====")
    print(f"{'config':26s} {'top1':>7s} {'KL':>7s}")
    res_out = {'n': n, 'mult': mult, 'L_cuts': L_cuts, 'keep_fracs': keep_fracs,
               'alphas': alphas, 'rows': []}
    for key in sorted(results):
        r = results[key]
        row = {'config': key, 'top1': float(np.mean(r['agree'])), 'kl': float(np.mean(r['kl']))}
        res_out['rows'].append(row)
        print(f"{key:26s} {row['top1']:7.3f} {row['kl']:7.3f}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json.dump(res_out, open(f"{RESULTS_DIR}/early_cut_quality.json", 'w'), indent=2)
    print(f"\nsaved {RESULTS_DIR}/early_cut_quality.json")


# ----------------------------------------------------------------------------- latency exp
def run_latency(thinker, proc, audio_tok, device, args):
    """True layer-split cost: layers[0:L] on mK + layers[L:] on K, vs full(N) and mK(no-cut)."""
    import io, glob, soundfile as sf, pyarrow.parquet as pq
    from data_mmsu import _resample
    import config as C

    core, layers, norm, lm_head = get_core(thinker)
    nlayers = len(layers)
    frac, mult = args.lat_frac, args.mult
    L_cuts = [int(x) for x in args.L_cuts.split(',')]

    f = glob.glob("./audio_attn/data/benchmarks/tedlium_long/data/test*.parquet")[0]
    au = next(pq.ParquetFile(f).iter_batches(batch_size=1, columns=["audio"])).to_pydict()["audio"][0]
    wav, sr = sf.read(io.BytesIO(au["bytes"])); wav = np.asarray(wav, np.float32)
    if wav.ndim > 1: wav = wav.mean(1)
    wav = _resample(wav, sr)[:args.lat_sec * C.TARGET_SR]

    SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
           "perceiving auditory and visual inputs, as well as generating text and speech.")
    conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "audio", "audio": wav},
                                         {"type": "text", "text": "Transcribe the audio."}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors='pt')
    inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
    ids = inp['input_ids'][0]; s, e = span(ids, audio_tok)
    enc = thinker.get_audio_features(inp['input_features'], feature_attention_mask=inp.get('feature_attention_mask'))
    embeds = thinker.get_input_embeddings()(ids)
    N = e - s; K = max(1, int(N * frac)); mK = min(N, mult * K)
    print(f"\n==== latency: N={N}, mK={mK}, K={K} ====", flush=True)

    def cuda_time(fn, iters=3, warmup=1):
        for _ in range(warmup): fn()
        torch.cuda.synchronize()
        st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters): fn()
        en.record(); torch.cuda.synchronize()
        return st.elapsed_time(en) / iters

    def capture_for(M):
        seq = torch.cat([embeds[:s], enc[:M], embeds[e:]], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=device)
        with LayerCapture(layers) as capt:
            thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, return_dict=True)
        return capt.cap, seq.shape[1]

    @torch.no_grad()
    def run_layers(cap, lo, hi, keep_idx, S):
        a0, k0 = cap[lo]
        keep_t = torch.as_tensor(keep_idx, device=device, dtype=torch.long)
        hidden = (a0[0] if a0 else k0['hidden_states']).index_select(1, keep_t)
        extra = [_slice_seq_axis(x, keep_t, S) for x in a0[1:]] if a0 else []
        kw = prune_kwargs({k: v for k, v in k0.items() if k != 'hidden_states'}, keep_t, S)
        for i in range(lo, hi):
            out = layers[i](hidden, *extra, **kw)
            hidden = out[0] if isinstance(out, tuple) else out
        return hidden

    rows = []

    def measure(name, fn):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ms = cuda_time(fn)
        mem = torch.cuda.max_memory_allocated() / 1e9
        rows.append({'config': name, 'ms': ms, 'peak_GB': mem})
        print(f"  {name:26s} {ms:8.1f} ms   {mem:6.2f} GB", flush=True)

    # full(N) and mK(no-cut): plain forwards
    cap_N, S_N = capture_for(N)
    measure('full (N)', lambda: run_layers(cap_N, 0, nlayers, list(range(S_N)), S_N))
    cap_mK, S_mK = capture_for(mK)
    measure('mK no-cut', lambda: run_layers(cap_mK, 0, nlayers, list(range(S_mK)), S_mK))

    # early cut at each L: layers[0:L] on mK (full S_mK) + layers[L:] on K survivors
    keep_audio = list(range(K))                                      # any K (cost-equivalent)
    keep_cut = sorted(list(range(s)) + [s + j for j in keep_audio] + list(range(s + mK, S_mK)))
    for L in L_cuts:
        if L < 1 or L >= nlayers: continue
        def fn(L=L):
            run_layers(cap_mK, 0, L, list(range(S_mK)), S_mK)        # seg1: mK through 0..L-1
            run_layers(cap_mK, L, nlayers, keep_cut, S_mK)           # seg2: K through L..end
        measure(f'early-cut L{L}', fn)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    json.dump({'N': N, 'mK': mK, 'K': K, 'frac': frac, 'mult': mult, 'rows': rows},
              open(f"{RESULTS_DIR}/early_cut_latency.json", 'w'), indent=2)
    print(f"saved {RESULTS_DIR}/early_cut_latency.json")


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', required=True)
    p.add_argument('--arch', default='qwen2_5')
    p.add_argument('--device', default='cuda')
    p.add_argument('--n_train', type=int, default=40)
    p.add_argument('--n_test', type=int, default=30)
    p.add_argument('--min_dur', type=int, default=60)
    p.add_argument('--max_dur', type=int, default=90)
    p.add_argument('--gen_tokens', type=int, default=32)
    p.add_argument('--g_last', type=int, default=16)
    p.add_argument('--mult', type=int, default=4)
    p.add_argument('--keep_fracs', default='0.1,0.25')
    p.add_argument('--L_cuts', default='2,4,6,8,12,18')
    p.add_argument('--alphas', default='0.0,0.5,1.0')
    p.add_argument('--selfcheck', action='store_true')
    p.add_argument('--no_latency', action='store_true')
    p.add_argument('--lat_frac', type=float, default=0.1)
    p.add_argument('--lat_sec', type=int, default=300)
    a = p.parse_args()

    # quality decision pass needs attention weights -> eager
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, a.device, attn='eager')
    print("Model loaded (eager).", flush=True)

    recs = load_long_clips(a.min_dur, a.max_dur, max_samples=a.n_train + a.n_test)
    ntr = min(a.n_train, len(recs) - 5)
    print(f"clips={len(recs)} train={ntr}", flush=True)

    # train Stage-1 ridge predictor on oracle g
    Xtr, ytr = [], []
    for rec in recs[:ntr]:
        try:
            inpR = make_R(thinker, proc, rec, a.device, a.gen_tokens)
            ids = inpR['input_ids'][0]; s, e = span(ids, audio_tok)
            enc = thinker.get_audio_features(inpR['input_features'],
                                             feature_attention_mask=inpR.get('feature_attention_mask'))
            embeds = thinker.get_input_embeddings()(ids)
            seq = torch.cat([embeds[:s], enc, embeds[e:]], 0).unsqueeze(0)
            am = torch.ones(seq.shape[:2], dtype=torch.long, device=a.device)
            out = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False,
                          output_attentions=True, return_dict=True)
            N = e - s; g = np.zeros(N)
            for att in out.attentions:
                g += att[0, :, -a.g_last:, s:s + N].sum(dim=(0, 1)).float().cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        Xtr.append(enc.float().cpu().numpy()); ytr.append((g - g.mean()) / (g.std() + 1e-6))
    w = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr))
    print(f"Stage-1 predictor trained on {len(Xtr)} clips.\n", flush=True)

    run_quality(thinker, proc, audio_tok, a.device, recs[ntr:], w, a)

    if not a.no_latency:
        # reload SDPA for realistic latency
        del thinker; torch.cuda.empty_cache()
        proc2, thinker2, _ = load_thinker(a.model_id, a.arch, a.device, attn='sdpa')
        run_latency(thinker2, proc2, audio_tok, a.device, a)

    print("\nDONE.")


if __name__ == '__main__':
    main()
