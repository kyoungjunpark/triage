"""End-to-end cost of one request, with the real pipeline.

Unlike early_cut_efficiency.py (a dummy keep set, no predictor, no attention read, prefill only), every arm here runs what it would run in deployment, and the clock covers the
encoder, the selection, the prefill, and decoding with the KV cache that selection actually left:

  full        all N audio tokens
  bincov      Stage 1 alone on transcription: the prior scores the encoder output, bin coverage
              keeps K, the language model never sees the rest (no Stage 2, so not Triage)
  triage2     top-K shortlist + prompt-suffix observation + precision fusion: the prior keeps its
              top K1, layers 0-1 run on them, the attention the prompt suffix (the rows after the
              audio) gives each shortlist token at those layers is read, precision fusion keeps K,
              and layers 2+ continue on the K (their cache holds K, the cache of layers 0-1 holds
              K1). With --task asr it runs this same selection at the transcription operating point,
              so K1 and K equal transcription Triage's (which uses a bin-coverage shortlist and
              every prompt row instead)
  fastv       FastV continued: layers 0-1 on all N, the last prompt row's attention there, keep K
              at layer 2, continue (cache of layers 0-1 holds N)
  speed       the waveform sped up with pitch kept (WSOLA, on the CPU, timed) until the encoder
              emits at most K tokens, then everything on those

The model runs SDPA. The rows a selection reads are computed inside the attention call of
layers 0-1 from that call's own post-RoPE queries and keys, with eager attention's arithmetic
(bf16 scores, causal mask, fp32 softmax cast back), so no N x N map is ever materialised and the
selection matches the eager evaluation harness. --selfcheck compares those rows with eager
attention maps on a short input before timing anything.

Each arm: warm-up, then --iters timed repetitions; per stage the median of CUDA-synchronised wall
times. Decoding generates exactly --T tokens (EOS ignored) so arms are compared at equal output
length; decode = generate(T) - generate(1). KV bytes are summed over the cache generate returns.

  python e2e_bench.py --arch qwen2_5 --model_id "$AA_M3B" --sec 300 --task mcq --r1 0.50 --r2 0.20 \
      --prior_npy $AA_ROOT/priors/qwen2_5_omni_3b.npy --selfcheck --out e2e_3b_300s_mcq.json
"""
from __future__ import annotations
import argparse, glob, io, json, os, statistics, sys, time

import numpy as np
import torch

from model_loader import load_thinker
from asr_full_matrix import _stratified
from transformers.integrations.sdpa_attention import sdpa_attention_forward, repeat_kv
from transformers.modeling_utils import AttentionInterface, ALL_ATTENTION_FUNCTIONS

TEDLIUM = os.environ.get("AA_TEDLIUM", "")
COOK_SYS = "You are a speech recognition model."
COOK_ASR = "Transcribe the English audio into text without any punctuation marks."
MCQ_Q = ("Question: Which statement best summarises what the speaker argues in this recording?\n"
         "Options:\n(A) The audience should change how they think about everyday decisions.\n"
         "(B) New technology will soon replace most traditional jobs.\n"
         "(C) Personal stories matter more than statistics in public debates.\n"
         "(D) Scientific progress depends mainly on government funding.\n"
         "Answer with the letter of the correct option.")

# ---------------------------------------------------------------------------- attention rows
ROWS = {"on": False, "L": 2, "q": None, "k": None, "out": {}}


def sdpa_with_rows(module, query, key, value, attention_mask, scaling=None, **kw):
    """SDPA for the output; for layers < ROWS['L'] on a prefill, also the attention that query rows
    ROWS['q'] give key columns ROWS['k'] (per head, summed over the rows), with eager's arithmetic."""
    out = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kw)
    li = getattr(module, "layer_idx", None)
    if ROWS["on"] and li is not None and li < ROWS["L"] and query.shape[2] > 1:
        qs = query[:, :, ROWS["q"], :]
        ks = repeat_kv(key, module.num_key_value_groups)
        sc = torch.matmul(qs, ks.transpose(2, 3)) * (scaling if scaling is not None else module.scaling)
        qpos = torch.arange(query.shape[2], device=query.device)[ROWS["q"]]
        kpos = torch.arange(ks.shape[2], device=query.device)
        sc = sc.masked_fill(kpos[None, :] > qpos[:, None], torch.finfo(sc.dtype).min)
        p = torch.softmax(sc, dim=-1, dtype=torch.float32).to(query.dtype)
        ROWS["out"][li] = p[0, :, :, ROWS["k"]].float().sum(1)      # [H, n_keys]
    return out


AttentionInterface.register("rb_sdpa_rows", sdpa_with_rows)


def pct_rank(x):
    x = np.asarray(x, float); r = np.empty(len(x)); r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r / max(len(x) - 1, 1)


# ---------------------------------------------------------------------------- the cut at layer L
def cut_hooks(layers, L, S, state):
    """At the prefill of an S-token sequence, call state['select']() at layer L (rows of layers < L are
    ready by then) to get the kept positions, then keep them at L and slice every later layer's
    position inputs alike. Decode steps pass through (SDPA: no mask on a single query)."""
    def hook(mod, args, kwargs, first):
        cp = kwargs.get("cache_position")
        if not (torch.is_tensor(cp) and cp.shape[-1] == S):
            if kwargs.get("attention_mask") is not None:
                kw = dict(kwargs); kw["attention_mask"] = None
                return args, kw
            return None
        if first:
            state["kp"] = state["select"]()
        kp = state["kp"]; kw = dict(kwargs)
        if first:
            if args:
                args = (args[0].index_select(1, kp),) + tuple(args[1:])
            else:
                kw["hidden_states"] = kw["hidden_states"].index_select(1, kp)
        m = kw.get("attention_mask")
        if torch.is_tensor(m):
            kw["attention_mask"] = m.index_select(-2, kp).index_select(-1, kp)
        for k_ in ("position_ids", "cache_position"):
            if torch.is_tensor(kw.get(k_)) and kw[k_].shape[-1] == S:
                kw[k_] = kw[k_].index_select(kw[k_].dim() - 1, kp)
        pe = kw.get("position_embeddings")
        if isinstance(pe, tuple):
            kw["position_embeddings"] = tuple(x.index_select(x.dim() - 2, kp) for x in pe)
        return args, kw
    return [layers[l].register_forward_pre_hook((lambda m_, a_, k_, _f=(l == L): hook(m_, a_, k_, _f)), with_kwargs=True)
            for l in range(L, len(layers))]


# ---------------------------------------------------------------------------- request
def load_wav(sec):
    """The first TEDLIUM talk (AA_TEDLIUM), cut or tiled to `sec` seconds."""
    import pyarrow.parquet as pq, soundfile as sf
    fs = sorted(glob.glob(TEDLIUM)) if TEDLIUM else []
    if not fs:
        raise SystemExit("set AA_TEDLIUM to the TEDLIUM parquet file: the request audio is its first talk")
    f = fs[0]
    au = next(pq.ParquetFile(f).iter_batches(batch_size=1, columns=["audio"])).to_pydict()["audio"][0]
    w, sr = sf.read(io.BytesIO(au["bytes"])); w = np.asarray(w, np.float32)
    if w.ndim > 1: w = w.mean(1)
    assert sr == 16000, sr
    need = int(sec * 16000)
    return w[:need] if len(w) >= need else np.tile(w, int(np.ceil(need / len(w))))[:need]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="qwen2_5", choices=["qwen2_5", "qwen3"])
    p.add_argument("--model_id", required=True)
    p.add_argument("--prior_npy", required=True)
    p.add_argument("--sec", type=float, default=300)
    p.add_argument("--task", choices=["asr", "mcq"], default="mcq")
    p.add_argument("--r1", type=float, required=True)
    p.add_argument("--r2", type=float, required=True)
    p.add_argument("--L", type=int, default=2)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--arms", default="full,bincov,triage2,fastv,speed")
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = "cuda"

    os.environ.pop("AA_RB_MOE_FAST", None)   # time HF's stock MoE block, as the paper's efficiency numbers do
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn="sdpa")
    thinker.eval()
    core = thinker.model if hasattr(thinker.model, "layers") else thinker.model.model
    layers = core.layers
    import copy
    for l in range(a.L):                       # layers 0..L-1 read rows; their own config copy routes to us
        c2 = copy.copy(layers[l].self_attn.config)
        c2._attn_implementation = "rb_sdpa_rows"
        layers[l].self_attn.config = c2
    emb = thinker.get_input_embeddings()
    w = torch.tensor(np.load(a.prior_npy), dtype=torch.float32, device=dev)
    wav = load_wav(a.sec)
    instr = COOK_ASR if a.task == "asr" else MCQ_Q

    def build(wv):
        """Prompt ids and inputs for a waveform, the audio span and the encoder output."""
        if a.arch == "qwen3":
            fe = proc.feature_extractor(wv, sampling_rate=16000, padding=True, truncation=False,
                                        max_length=len(wv), return_attention_mask=True, return_tensors="pt")
            feats = fe["input_features"].to(dev, torch.bfloat16); fm = fe["attention_mask"].to(dev)
            enc = thinker.get_audio_features(feats, feature_attention_mask=fm)
            pre = proc.tokenizer(f"<|im_start|>system\n{COOK_SYS}<|im_end|>\n<|im_start|>user\n", return_tensors="pt").input_ids[0]
            post = proc.tokenizer(f"\n{instr}<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt").input_ids[0]
            return emb(pre.to(dev)), enc, emb(post.to(dev))
        conv = [{"role": "system", "content": [{"type": "text", "text": COOK_SYS}]},
                {"role": "user", "content": [{"type": "audio", "audio": wv}, {"type": "text", "text": instr}]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        # One processor call keeps only the extractor's 300 s window, so longer audio is encoded one
        # window at a time and concatenated, as early_cut_efficiency.py does.
        win = getattr(proc.feature_extractor, "n_samples", None) or 300 * 16000
        inp = proc(text=text, audio=[wv[:win]], sampling_rate=16000, return_tensors="pt")
        inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
        ids = inp["input_ids"][0]; ap = (ids == audio_tok).nonzero(as_tuple=True)[0]; s, e = int(ap[0]), int(ap[-1]) + 1
        enc = thinker.get_audio_features(inp["input_features"], feature_attention_mask=inp.get("feature_attention_mask"))
        encs = [enc]
        for s0 in range(win, len(wv), win):
            seg = wv[s0:s0 + win]
            if len(seg) < 16000:                       # a sub-second tail encodes to nothing useful
                break
            f = proc(text="x", audio=[seg], sampling_rate=16000, return_tensors="pt")
            f = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in f.items()}
            e_ = thinker.get_audio_features(f["input_features"], feature_attention_mask=f.get("feature_attention_mask"))
            encs.append(e_.reshape(-1, e_.shape[-1]) if e_.dim() == 3 else e_)
        ev = emb(ids)
        return ev[:s], torch.cat(encs, 0) if len(encs) > 1 else enc, ev[e:]

    def generate(seq, T):
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        return thinker.generate(inputs_embeds=seq, attention_mask=am, max_new_tokens=T, min_new_tokens=T, do_sample=False,
                                num_beams=1, return_dict_in_generate=True, eos_token_id=None, pad_token_id=0)

    def kv_bytes(cache):
        tot = 0
        for lay in getattr(cache, "layers", []):
            for t in (getattr(lay, "keys", None), getattr(lay, "values", None)):
                if torch.is_tensor(t): tot += t.numel() * t.element_size()
        if not tot and hasattr(cache, "key_cache"):
            tot = sum(t.numel() * t.element_size() for t in cache.key_cache + cache.value_cache)
        return tot

    sync = torch.cuda.synchronize

    @torch.no_grad()
    def run(arm, T):
        """One request through `arm`; returns per-stage seconds, generated ids, KV bytes, kept counts."""
        st = {}
        sync(); t0 = time.perf_counter()
        wv = wav
        if arm == "speed":
            from audiotsm import wsola
            from audiotsm.io.array import ArrayReader, ArrayWriter
            def tsm(f):
                o_ = ArrayWriter(channels=1)
                wsola(channels=1, speed=f, frame_length=512, synthesis_hop=256).run(ArrayReader(wav[None, :].copy()), o_)
                return o_.data[0].astype(np.float32)
            if run.f is None:   # untimed: fit the speed-up once, as the harness does (n = (nv + b) / f - b)
                f = max(1.0, run.N / run.K)
                for _ in range(3):
                    n2 = build(tsm(f))[1].shape[0]
                    if run.K - max(1, round(0.03 * run.K)) <= n2 <= run.K:
                        break
                    b = min(max((run.N / f - n2) / (1 - 1 / f), -0.5 * run.K), 0.5 * run.N)
                    f = max(1.0, (run.N + b) / (run.K + b))
                run.f = f
                sync(); t0 = time.perf_counter()
            wv = tsm(run.f)                                       # timed: one WSOLA pass and one encode
            pre, enc, post = build(wv)
            enc = enc[:run.K] if run.K else enc
        else:
            pre, enc, post = build(wv)
        sync(); st["encoder"] = time.perf_counter() - t0       # (speed: WSOLA + encoder, all fits)
        N = enc.shape[0]; K = max(1, int(N * a.r2)); K1 = min(N, max(2, int(N * a.r1)))
        if arm == "speed":
            N, K = run.N, run.K                                  # the original clip's N and budget
        t1 = time.perf_counter()
        hooks, state, kept = [], {}, {"N": N}
        if arm in ("full", "speed"):
            sub = enc
        else:
            sc = (enc.float() @ w[:-1] + w[-1]).cpu().numpy()
            if arm == "bincov":
                sub = enc[torch.as_tensor(np.sort(_stratified(np.arange(N), sc, K)), device=dev)]
            elif arm == "triage2":
                idx1 = np.sort(np.argsort(sc)[-K1:]); sub = enc[torch.as_tensor(idx1, device=dev)]
                rp = pct_rank(sc[idx1]); kept["K1"] = K1
            else:   # fastv
                sub = enc
        s = pre.shape[0]; n = sub.shape[0]; S = s + n + post.shape[0]
        if arm in ("triage2", "fastv"):
            ROWS.update(on=True, L=a.L, out={}, k=slice(s, s + n),
                        q=(slice(s + n, S) if arm == "triage2" else slice(S - 1, S)))

            def select():
                cum = sum(ROWS["out"][l] for l in range(a.L)).cpu().numpy()        # [H, n]
                if arm == "triage2":
                    obs = pct_rank(cum.sum(0)); conf = pct_rank(cum.mean(0) / (cum.std(0) + 1e-8))
                    keep = np.argsort(conf * obs + (1 - conf) * rp)[-K:]
                else:
                    keep = np.argsort(cum.sum(0))[-K:]
                kp = list(range(s)) + [s + int(j) for j in np.sort(keep)] + list(range(s + n, S))
                ROWS["on"] = False
                return torch.as_tensor(kp, device=dev)
            state["select"] = select
            hooks = cut_hooks(layers, a.L, S, state)
        seq = torch.cat([pre, sub.to(pre.dtype), post], 0).unsqueeze(0)
        sync(); st["select"] = time.perf_counter() - t1           # prior + Stage-1 cut (rows: inside prefill)
        try:
            t2 = time.perf_counter(); g = generate(seq, T); sync(); st["generate"] = time.perf_counter() - t2
        finally:
            for h in hooks: h.remove()
            ROWS["on"] = False
        kept.update(K=K, S=S, n_lm=n)
        return st, g.sequences[0].tolist(), kv_bytes(g.past_key_values), kept

    run.N = run.K = run.f = None
    if a.selfcheck:   # rows from our SDPA path vs eager attention maps, on 20 s of the same audio
        pre, enc, post = build(wav[:16000 * 20]); s = pre.shape[0]; n = enc.shape[0]
        seq = torch.cat([pre, enc.to(pre.dtype), post], 0).unsqueeze(0); S = seq.shape[1]
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        ROWS.update(on=True, L=a.L, out={}, k=slice(s, s + n), q=slice(s + n, S))
        with torch.no_grad():
            thinker(inputs_embeds=seq, attention_mask=am, use_cache=False)
        ours = {l: ROWS["out"][l].clone() for l in range(a.L)}; ROWS["on"] = False
        # reference: the same forward in eager (materialised causal mask), maps read off layers 0..L-1
        saved = (core.config._attn_implementation, [layers[l].self_attn.config._attn_implementation for l in range(a.L)])
        core.config._attn_implementation = "eager"
        for l in range(a.L): layers[l].self_attn.config._attn_implementation = "eager"
        caps = {}
        hs = [layers[l].self_attn.register_forward_hook(lambda m_, i_, o_, l=l: caps.__setitem__(l, o_[1])) for l in range(a.L)]
        try:
            with torch.no_grad():
                thinker(inputs_embeds=seq, attention_mask=am, use_cache=False)
        finally:
            for x in hs: x.remove()
            core.config._attn_implementation = saved[0]
            for l in range(a.L): layers[l].self_attn.config._attn_implementation = saved[1][l]
        for l in range(a.L):
            ref = caps[l][0, :, s + n:S, s:s + n].float().sum(1)
            rel = float((ours[l] - ref).abs().max() / (ref.abs().max() + 1e-9))
            k3 = max(1, n // 3)
            jac = len(set(torch.topk(ours[l].sum(0), k3).indices.tolist()) & set(torch.topk(ref.sum(0), k3).indices.tolist())) / k3
            print(f"[selfcheck] layer {l}: rows max rel diff {rel:.2e}, top-third overlap {jac:.3f}", flush=True)
            # layer 0 sees identical inputs, so its rows must match; deeper layers see SDPA-vs-eager rounding
            # of the layers below, so only the selection they imply has to agree
            assert jac > 0.97 and (l > 0 or rel < 2e-2), "row recompute disagrees with eager attention"
        del caps, ours

    if a.arch == "qwen2_5":   # 25 audio tokens per second; fewer means the audio was cut short
        n0 = build(wav)[1].shape[0]
        assert n0 >= 0.98 * 25 * a.sec, f"N={n0} for {a.sec:.0f} s of audio: truncated"
    res = {"args": vars(a), "arms": {}}
    for arm in a.arms.split(","):
        if arm == "speed":
            st0, _, _, k0 = run("full", 1); run.N = k0["N"]; run.K = max(1, int(k0["N"] * a.r2))
        run(arm, 2)                                               # warm-up
        reps = []
        for _ in range(a.iters):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            s1, _, _, _ = run(arm, 1)
            sT, ids, kvb, kept = run(arm, a.T)
            reps.append({"encoder": sT["encoder"], "select": sT["select"], "prefill": s1["generate"],
                         "decode": sT["generate"] - s1["generate"], "total": sT["encoder"] + sT["select"] + sT["generate"],
                         "peak_GB": torch.cuda.max_memory_allocated() / 1e9})
        med = {k: statistics.median(r[k] for r in reps) for k in reps[0]}
        res["arms"][arm] = {"median": med, "reps": reps, "kv_bytes": kvb, "kept": kept, "first_ids": ids[:16],
                            "speed_factor": run.f}
        print(f"{arm:8s} N={kept['N']} K={kept['K']} lm_tokens={kept['n_lm']}  " +
              "  ".join(f"{k} {v:.3f}" for k, v in med.items()) + f"  KV {kvb/1e9:.3f} GB", flush=True)
        run.N = run.K = run.f = None
    json.dump(res, open(a.out, "w"), indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
