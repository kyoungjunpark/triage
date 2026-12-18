"""Batched serving with the KV cache the real pipeline leaves.

For each arm, one request runs the real pipeline, as in e2e_bench.py: encoder, prior, Stage-1 shortlist of K1,
layers 0-1 on it, the attention the prompt suffix gives each shortlist token there, the Stage-2 cut to K at layer
2, layers 2+ on the K (HF generate, one token). Its cache holds real keys and values with the real per-layer
lengths: layers 0-1 hold the K1 shortlist, layers 2+ hold K (full audio: N everywhere). That cache is
replicated to batch B, and the B streams decode T tokens together: greedy, SDPA, one forward per step, the
positions continuing the prefill's.

For each B: whether T steps fit in memory, the aggregate decode throughput over the T steps (B*T tokens / wall
time, CUDA-synchronised), and peak memory. The stream count is the largest B that decodes T steps: B runs up the
printed grid (batch_throughput.py) and past its 1024 ceiling, then is refined between the last success and the
first failure. Check before timing: at B = 1 the manual loop should reproduce generate()'s T tokens from the same
request; the match count is stored and a WARNING is printed when they differ.

Arms: `full`, and `triage2` (top-K shortlist + prompt-suffix observation + precision fusion, as in e2e_bench.py).
The `asr:` points run triage2's selection at the transcription operating points, which keeps the same K1 and K, and
so the same cache lengths, as transcription Triage (bin-coverage shortlist, every prompt row observed).

  python batch_real.py --arch qwen2_5 --model_id "$AA_M3B" --sec 300 --prior_npy $AA_ROOT/priors/qwen2_5_omni_3b.npy \
      --points mcq:0.65:0.45,mcq:0.50:0.20,asr:0.85:0.65,asr:0.80:0.50 --T 64 --out batch_real_3b_300s.json
"""
from __future__ import annotations
import argparse, gc, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e_bench as E                       # ROWS + its SDPA row interface, cut_hooks, pct_rank, load_wav, prompts
from model_loader import load_thinker
from transformers import DynamicCache

GRID = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 4096]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="qwen2_5", choices=["qwen2_5", "qwen3"])
    p.add_argument("--model_id", required=True)
    p.add_argument("--prior_npy", required=True)
    p.add_argument("--sec", type=float, default=300)
    p.add_argument("--points", required=True, help="task:r1:r2,... (task mcq or asr); a full-audio arm runs once per task")
    p.add_argument("--L", type=int, default=2)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--max_B", type=int, default=4096)
    p.add_argument("--refine", type=int, default=6, help="bisection steps between the last fit and the first OOM")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = "cuda"

    os.environ.pop("AA_RB_MOE_FAST", None)   # stock HF MoE, as e2e_bench and the paper's numbers
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn="sdpa")
    thinker.eval()
    core = thinker.model if hasattr(thinker.model, "layers") else thinker.model.model
    layers = core.layers
    import copy
    for l in range(a.L):
        c2 = copy.copy(layers[l].self_attn.config)
        c2._attn_implementation = "rb_sdpa_rows"
        layers[l].self_attn.config = c2
    emb = thinker.get_input_embeddings()
    w = torch.tensor(np.load(a.prior_npy), dtype=torch.float32, device=dev)
    wav = E.load_wav(a.sec)

    def build(wv, instr):
        """As e2e_bench.build: prompt embeddings around the audio span and the encoder output."""
        if a.arch == "qwen3":
            fe = proc.feature_extractor(wv, sampling_rate=16000, padding=True, truncation=False,
                                        max_length=len(wv), return_attention_mask=True, return_tensors="pt")
            feats = fe["input_features"].to(dev, torch.bfloat16); fm = fe["attention_mask"].to(dev)
            enc = thinker.get_audio_features(feats, feature_attention_mask=fm)
            pre = proc.tokenizer(f"<|im_start|>system\n{E.COOK_SYS}<|im_end|>\n<|im_start|>user\n", return_tensors="pt").input_ids[0]
            post = proc.tokenizer(f"\n{instr}<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt").input_ids[0]
            return emb(pre.to(dev)), enc, emb(post.to(dev))
        conv = [{"role": "system", "content": [{"type": "text", "text": E.COOK_SYS}]},
                {"role": "user", "content": [{"type": "audio", "audio": wv}, {"type": "text", "text": instr}]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        win = getattr(proc.feature_extractor, "n_samples", None) or 300 * 16000
        inp = proc(text=text, audio=[wv[:win]], sampling_rate=16000, return_tensors="pt")
        inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
        ids = inp["input_ids"][0]; ap = (ids == audio_tok).nonzero(as_tuple=True)[0]; s, e = int(ap[0]), int(ap[-1]) + 1
        enc = thinker.get_audio_features(inp["input_features"], feature_attention_mask=inp.get("feature_attention_mask"))
        encs = [enc]
        for s0 in range(win, len(wv), win):
            seg = wv[s0:s0 + win]
            if len(seg) < 16000:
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

    def layer_kv(cache):
        """[(keys, values)] per layer of an HF cache (4.57 `layers`, or the older key_cache lists)."""
        if hasattr(cache, "layers") and cache.layers and hasattr(cache.layers[0], "keys"):
            return [(lay.keys, lay.values) for lay in cache.layers]
        return list(zip(cache.key_cache, cache.value_cache))

    @torch.no_grad()
    def prefill(arm, task, r1, r2, T_ref):
        """One request through the real pipeline. Returns its cache, the first token, the layer-0 length the decode
        positions continue from, kept counts, and generate()'s T_ref tokens from the same request (the check)."""
        instr = E.COOK_ASR if task == "asr" else E.MCQ_Q
        pre, enc, post = build(wav, instr)
        N = enc.shape[0]; K = max(1, int(N * r2)); K1 = min(N, max(2, int(N * r1)))
        hooks, state, kept = [], {}, {"N": N, "K": K, "K1": K1 if arm == "triage2" else N}
        if arm == "full":
            sub = enc
        else:
            sc = (enc.float() @ w[:-1] + w[-1]).cpu().numpy()
            idx1 = np.sort(np.argsort(sc)[-K1:]); sub = enc[torch.as_tensor(idx1, device=dev)]
            rp = E.pct_rank(sc[idx1])
        s = pre.shape[0]; n = sub.shape[0]; S = s + n + post.shape[0]
        seq = torch.cat([pre, sub.to(pre.dtype), post], 0).unsqueeze(0)

        def arm_hooks():
            if arm != "triage2":
                return []
            E.ROWS.update(on=True, L=a.L, out={}, k=slice(s, s + n), q=slice(s + n, S))

            def select():
                cum = sum(E.ROWS["out"][l] for l in range(a.L)).cpu().numpy()        # [H, n]
                obs = E.pct_rank(cum.sum(0)); conf = E.pct_rank(cum.mean(0) / (cum.std(0) + 1e-8))
                keep = np.argsort(conf * obs + (1 - conf) * rp)[-K:]
                kp = list(range(s)) + [s + int(j) for j in np.sort(keep)] + list(range(s + n, S))
                E.ROWS["on"] = False
                return torch.as_tensor(kp, device=dev)
            state["select"] = select
            return E.cut_hooks(layers, a.L, S, state)

        hooks = arm_hooks()
        try:
            ref = generate(seq, T_ref).sequences[0].tolist()
        finally:
            for h in hooks: h.remove()
            E.ROWS["on"] = False
        hooks = arm_hooks()
        try:
            g = generate(seq, 1)
        finally:
            for h in hooks: h.remove()
            E.ROWS["on"] = False
        kv = [(k_.detach(), v_.detach()) for k_, v_ in layer_kv(g.past_key_values)]
        kept["lens"] = sorted({int(k_.shape[2]) for k_, _ in kv})
        kept["S"] = S
        return kv, int(g.sequences[0, -1]), S, kept, ref, g

    @torch.no_grad()
    def decode(kv, tok0, S, B, T):
        """B copies of the cache decode T tokens together. Returns tokens of stream 0, seconds, peak GB."""
        cache = DynamicCache()
        for l, (k_, v_) in enumerate(kv):
            cache.update(k_.expand(B, -1, -1, -1).contiguous(), v_.expand(B, -1, -1, -1).contiguous(), l)
        ids = torch.full((B, 1), tok0, dtype=torch.long, device=dev)
        out_ids = [tok0]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for t in range(T):
            o = thinker(input_ids=ids, past_key_values=cache, use_cache=True,
                        cache_position=torch.tensor([S + t], device=dev))
            ids = o.logits[:, -1].argmax(-1, keepdim=True)
            out_ids.append(int(ids[0, 0]))
            del o
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        del cache, ids
        return out_ids, dt

    def try_B(kv, tok0, S, B, T):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            _, dt = decode(kv, tok0, S, B, T)
            return {"B": B, "ok": True, "sec": dt, "tok_s": B * T / dt, "peak_GB": torch.cuda.max_memory_allocated() / 1e9}
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            return {"B": B, "ok": False}

    pts = []
    for spec in a.points.split(","):
        task, r1, r2 = spec.split(":"); pts.append((task, float(r1), float(r2)))
    arms = []
    for task in dict.fromkeys(t for t, _, _ in pts):
        arms.append(("full", task, 1.0, 1.0))
        arms += [("triage2", t, r1, r2) for t, r1, r2 in pts if t == task]
    res = {"args": vars(a), "gpu": torch.cuda.get_device_name(0),
           "gpu_total_GB": torch.cuda.get_device_properties(0).total_memory / 1e9, "arms": []}
    for arm, task, r1, r2 in arms:
        gc.collect(); torch.cuda.empty_cache()
        kv, tok0, S, kept, ref, g = prefill(arm, task, r1, r2, a.T)
        del g
        mine, _ = decode(kv, tok0, S, 1, a.T - 1)        # the check: same request, same T tokens as generate()
        same = sum(x == y for x, y in zip(mine, ref)); kv_b = sum(k_.numel() * k_.element_size() * 2 for k_, _ in kv)
        print(f"[{arm} {task} {r1}/{r2}] N={kept['N']} K1={kept['K1']} K={kept['K']} cache lengths {kept['lens']}, "
              f"KV {kv_b / 1e6:.1f} MB/stream; manual decode = generate() on {same}/{len(ref)} tokens", flush=True)
        if same != len(ref):
            print("  WARNING: the manual decode loop disagrees with generate(); positions or cache handling differ", flush=True)
        try_B(kv, tok0, S, 1, 2)                        # warm-up
        runs, last_ok, first_bad = [], None, None
        for B in [b for b in GRID if b <= a.max_B]:
            r = try_B(kv, tok0, S, B, a.T); runs.append(r)
            print(f"  B={B:5d} " + (f"{r['tok_s']:9.1f} tok/s  peak {r['peak_GB']:.1f} GB" if r["ok"] else "OOM"), flush=True)
            if r["ok"]:
                last_ok = r
            else:
                first_bad = B
                break
        if last_ok and first_bad:
            lo, hi = last_ok["B"], first_bad
            for _ in range(a.refine):
                if hi - lo <= 1:
                    break
                mid = (lo + hi) // 2
                r = try_B(kv, tok0, S, mid, a.T); runs.append(r)
                print(f"  B={mid:5d} " + (f"{r['tok_s']:9.1f} tok/s  peak {r['peak_GB']:.1f} GB" if r["ok"] else "OOM"), flush=True)
                if r["ok"]:
                    lo, last_ok = mid, r
                else:
                    hi = mid
        res["arms"].append({"arm": arm, "task": task, "r1": r1, "r2": r2, "kept": kept, "kv_MB_per_stream": kv_b / 1e6,
                            "check_same_tokens": same, "check_T": len(ref), "runs": runs,
                            "max_B": last_ok["B"] if last_ok else 0, "tok_s_at_max": last_ok["tok_s"] if last_ok else 0,
                            "hit_ceiling": first_bad is None})
        print(f"  -> streams {res['arms'][-1]['max_B']}" + (" (grid ceiling)" if first_bad is None else ""), flush=True)
        del kv
        json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
