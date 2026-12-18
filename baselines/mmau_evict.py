"""MMAU-mini eviction (accuracy) — another benchmark (speech/sound/music MC QA), incl.
IBM (uniform_pool/sample) and AudioKV (whisper word-grounded) vs ours. Streams the parquet
(audio embedded) to avoid loading all 1000 clips at once."""
from __future__ import annotations
import os, sys, json, io, argparse, glob
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from data_mmsu import _resample
from probe_learnability import build, ridge_fit, ridge_pred, mlp_fit
from importance_evict import clip_enc_g
from ibm_baselines import uniform_pool, uniform_sample, sel_emb
from evict_final import splice_emb
from mmar_evict import MRec

MMAU = os.path.join(os.environ.get("AA_DATA_ROOT", "./audio_attn/data"), "benchmarks", "MMAU_mini")
LETTERS = ['A', 'B', 'C', 'D', 'E', 'F']


def decode_bytes(b):
    import soundfile as sf
    try:
        wav, sr = sf.read(io.BytesIO(b)); wav = np.asarray(wav, np.float32)
        if wav.ndim > 1: wav = wav.mean(1)
        return _resample(wav, sr)
    except Exception:
        import av
        c = av.open(io.BytesIO(b)); st = c.streams.audio[0]
        r = av.audio.resampler.AudioResampler(format='flt', layout='mono', rate=C.TARGET_SR)
        ch = []
        for fr in c.decode(st):
            o = r.resample(fr); o = o if isinstance(o, list) else [o]
            for x in o:
                if x is not None: ch.append(x.to_ndarray().reshape(-1))
        c.close(); return np.concatenate(ch).astype(np.float32)


def load_mmau(n):
    import pyarrow.parquet as pq
    f = glob.glob(f"{MMAU}/**/*.parquet", recursive=True)[0]
    recs = []
    for b in pq.ParquetFile(f).iter_batches(batch_size=32,
            columns=["context", "instruction", "choices", "answer"]):
        d = b.to_pydict()
        for ctx, ins, ch, ans in zip(d["context"], d["instruction"], d["choices"], d["answer"]):
            ch = [str(x) for x in ch]
            if not (2 <= len(ch) <= 6): continue
            try:
                wav = decode_bytes(ctx["bytes"])
            except Exception:
                continue
            recs.append(MRec(wav, str(ins), ch, str(ans), "?"))
            if len(recs) >= n: return recs
    return recs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', required=True)
    p.add_argument('--n_train', type=int, default=120)
    p.add_argument('--n_test', type=int, default=150)
    p.add_argument('--g_last', type=int, default=4)
    p.add_argument('--fracs', default='0.05,0.1,0.25,0.5')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    fracs = [float(x) for x in a.fracs.split(',')]

    from transformers import (Qwen2_5OmniProcessor,
                              Qwen2_5OmniThinkerForConditionalGeneration, pipeline)
    proc = Qwen2_5OmniProcessor.from_pretrained(a.model_id)
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        a.model_id, dtype=torch.bfloat16, attn_implementation='eager')
    thinker.requires_grad_(False); thinker.to(a.device).eval()
    audio_tok = thinker.config.audio_token_id
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-base",
                   torch_dtype=torch.float16, device=a.device)
    recs = load_mmau(a.n_train + a.n_test)
    print(f"MMAU loaded {len(recs)}", flush=True)
    cids = torch.tensor([proc.tokenizer.encode(x, add_special_tokens=False)[0] for x in LETTERS], device=a.device)

    Xtr, ytr = [], []
    for rec in recs[:a.n_train]:
        try:
            enc, g, s, e, _ = clip_enc_g(thinker, build(proc, rec, a.device), audio_tok, a.g_last)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        Xtr.append(enc.float().cpu().numpy()); ytr.append((g-g.mean())/(g.std()+1e-6))
    Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
    w = ridge_fit(Xtr, ytr); net = mlp_fit(Xtr, ytr, a.device)
    def mlp_pred(X):
        with torch.no_grad():
            return net(torch.tensor(X, dtype=torch.float32, device=a.device)).squeeze(-1).cpu().numpy()
    print(f"predictor trained on {len(ytr)} tokens", flush=True)

    def akv(wav, N, rng):
        out = asr({"array": wav, "sampling_rate": C.TARGET_SR}, return_timestamps="word", chunk_length_s=30)
        sp = [(float(c["timestamp"][0]), float(c["timestamp"][1])) for c in out.get("chunks", [])
              if c.get("timestamp") and c["timestamp"][0] is not None and c["timestamp"][1] is not None]
        dur = len(wav)/C.TARGET_SR; dt = dur/max(N,1); sc = np.zeros(N)
        for i in range(N):
            t0, t1 = i*dt, (i+1)*dt
            for (x, y) in sp:
                if t1 > x and t0 < y: sc[i] = 1.0; break
        return sc + rng.random(N)*1e-3

    methods = ['mlp_select', 'linear_select', 'oracle', 'uniform_pool', 'uniform_sample', 'audiokv', 'random']
    acc = {m: {f: 0 for f in fracs} for m in methods}
    acc_full = total = 0; rng = np.random.default_rng(0)
    for rec in recs[a.n_train:]:
        gt = rec.answer_letter()
        if gt not in LETTERS: continue
        gi = LETTERS.index(gt)
        try:
            inputs = build(proc, rec, a.device)
            enc, g, s, e, full_last = clip_enc_g(thinker, inputs, audio_tok, a.g_last)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        N = e - s; encf = enc.float().cpu().numpy()
        acc_full += int(full_last[cids].argmax().item() == gi); total += 1
        sc = {'mlp_select': mlp_pred(encf), 'linear_select': ridge_pred(w, encf), 'oracle': g,
              'audiokv': akv(rec.audio, N, rng), 'random': rng.random(N)}
        for f in fracs:
            k = max(1, int(N*f))
            for m in methods:
                if m == 'uniform_pool': em = uniform_pool(enc, k)
                elif m == 'uniform_sample': em = uniform_sample(enc, k)
                else: em = sel_emb(enc, np.argsort(sc[m])[-k:])
                last, _ = splice_emb(thinker, inputs, em, s, e, 1, a.device)
                acc[m][f] += int(last[-1][cids].argmax().item() == gi)

    print(f"\n==== MMAU-mini accuracy vs keep (full={acc_full/max(total,1):.3f}, n={total}) ====")
    print("method          " + "  ".join(f"{int(f*100):>4d}%" for f in fracs))
    res = {'full': acc_full/max(total,1), 'n': total, 'fracs': fracs, 'acc': {}}
    for m in methods:
        row = [acc[m][f]/max(total,1) for f in fracs]; res['acc'][m] = row
        print(f"{m:15s} " + "  ".join(f"{v:.3f}" for v in row))
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=2); print(f"saved {a.out}")


if __name__ == '__main__':
    main()
