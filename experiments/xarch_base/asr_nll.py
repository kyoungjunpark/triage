"""ASR home-turf comparison (LibriSpeech test-clean). IBM/AudioKV target ASR; we only
tested QA/understanding. Here: does compressed audio still support transcribing the
GROUND-TRUTH text? Teacher-force the GT transcript and measure token-accuracy + NLL
(fast, no generation). Lower NLL / higher token-acc = better lexical preservation.

Methods: ours (linear/mlp select), oracle, IBM (uniform_pool/sample), AudioKV (whisper
word-grounded), random. Frozen LLM."""
from __future__ import annotations
import os, sys, json, argparse, io, glob
import torch, torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from data_mmsu import _resample
from probe_learnability import ridge_fit, ridge_pred, mlp_fit
from ibm_baselines import uniform_pool, uniform_sample, sel_emb
from evict_final import splice_emb

LS = os.environ.get("AA_LS", "./audio_attn/data/benchmarks/librispeech/clean/test")
SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
       "perceiving auditory and visual inputs, as well as generating text and speech.")


def load_ls(n):
    import pyarrow.parquet as pq, soundfile as sf
    rows = []
    for f in sorted(glob.glob(f"{LS}/*.parquet")):
        t = pq.ParquetFile(f)
        for b in t.iter_batches(batch_size=64, columns=["audio", "text"]):
            d = b.to_pydict()
            for au, tx in zip(d["audio"], d["text"]):
                try:
                    wav, sr = sf.read(io.BytesIO(au["bytes"]))
                    wav = np.asarray(wav, np.float32)
                    if wav.ndim > 1: wav = wav.mean(1)
                    rows.append((_resample(wav, sr), tx))
                except Exception:
                    continue
                if len(rows) >= n: return rows
    return rows


def build_asr(proc, wav, gt_text, device, arch='qwen2_5', max_sec=None):
    """Teacher-forced ASR build. arch-aware: for qwen3 (Qwen3-Omni-30B MoE) disable the
    processor's default 30-s audio truncation and cast input_features to bf16 (audio tower
    runs bf16 while processor emits float32); mirrors mmsu_qwen3.py / msweep_mcq.py. The
    qwen2_5 path is UNCHANGED when called with defaults. max_sec (optional) truncates the
    waveform to at most max_sec seconds at 16 kHz to bound the O(N^2) output_attentions
    footprint on long utterances (OOM guard for 30B)."""
    import numpy as _np
    if max_sec is not None:
        cap = int(max_sec * 16000)
        if len(wav) > cap:
            wav = _np.asarray(wav)[:cap]
    if arch == 'phi4':
        # Phi-4 marks the audio slot with <|audio_1|>; the processor takes (wav, sr) tuples. The
        # teacher-forced tail is shared with the other arches.
        _msg = '<|audio_1|>\nTranscribe the audio into text.'
        _text = proc.tokenizer.apply_chat_template([{"role": "user", "content": _msg}],
                                                   tokenize=False, add_generation_prompt=True)
        inp = proc(text=_text, audios=[(wav, 16000)], return_tensors='pt')
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        gt_ids = proc.tokenizer(gt_text, add_special_tokens=False,
                                return_tensors='pt').input_ids.to(device)
        inp['input_ids'] = torch.cat([inp['input_ids'], gt_ids], 1)
        inp['attention_mask'] = torch.cat([inp['attention_mask'], torch.ones_like(gt_ids)], 1)
        return inp, gt_ids.shape[1]
    if arch == 'voxtral':
        # Voxtral's processor takes an audio *path* and rejects `add_generation_prompt`
        # ("Kwargs ['add_generation_prompt'] are not supported"), so it needs its own build. The
        # teacher-forced tail below is arch-independent and is shared.
        import os as _os, tempfile as _tf, shutil as _sh, soundfile as _sf
        _d = _tf.mkdtemp(); _fn = _os.path.join(_d, 'a.wav'); _sf.write(_fn, wav, 16000)
        _conv = [{"role": "user", "content": [{"type": "audio", "path": _fn},
                                              {"type": "text",
                                               "text": "Transcribe the audio into text."}]}]
        inp = proc.apply_chat_template(_conv, return_tensors='pt')
        _sh.rmtree(_d, ignore_errors=True)   # the processor has read the file
        tmp = {}
        for k, v in inp.items():
            if torch.is_tensor(v):
                v = v.to(device)
                if k == 'input_features':
                    v = v.to(torch.bfloat16)
            tmp[k] = v
        inp = tmp
        gt_ids = proc.tokenizer(gt_text, add_special_tokens=False,
                                return_tensors='pt').input_ids.to(device)
        inp['input_ids'] = torch.cat([inp['input_ids'], gt_ids], 1)
        inp['attention_mask'] = torch.cat([inp['attention_mask'], torch.ones_like(gt_ids)], 1)
        return inp, gt_ids.shape[1]
    conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "audio", "audio": wav},
                                         {"type": "text", "text": "Transcribe the audio into text."}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    if arch == 'qwen3':
        inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors='pt',
                   truncation=False, max_length=max(len(wav), 16000), return_attention_mask=True)
        tmp = {}
        for k, v in inp.items():
            if torch.is_tensor(v):
                v = v.to(device)
                if k == 'input_features':        # audio tower runs bf16; processor emits float32
                    v = v.to(torch.bfloat16)
            tmp[k] = v
        inp = tmp
    else:
        inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors='pt')
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
    gt_ids = proc.tokenizer(gt_text, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
    inp['input_ids'] = torch.cat([inp['input_ids'], gt_ids], 1)
    inp['attention_mask'] = torch.cat([inp['attention_mask'], torch.ones_like(gt_ids)], 1)
    return inp, gt_ids.shape[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', required=True)
    p.add_argument('--n_train', type=int, default=60)
    p.add_argument('--n_test', type=int, default=80)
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
    rows = load_ls(a.n_train + a.n_test)
    print(f"LibriSpeech rows {len(rows)}", flush=True)

    @torch.no_grad()
    def full_pass(wav, gt_text):
        inp, L = build_asr(proc, wav, gt_text, a.device)
        ids = inp['input_ids'][0]; ap = (ids == audio_tok).nonzero(as_tuple=True)[0]
        s, e = int(ap[0]), int(ap[-1]) + 1
        out = thinker(**inp, output_attentions=True, use_cache=False, return_dict=True)
        g = torch.zeros(e - s, device=a.device)
        for att in out.attentions: g += att[0, :, -L:, s:e].sum(dim=(0, 1)).float()
        enc = thinker.get_audio_features(inp['input_features'], feature_attention_mask=inp.get('feature_attention_mask'))
        return inp, s, e, L, enc, g.cpu().numpy(), ids[-L:]

    def metrics(logits, gt_ids, L):
        lp = logits[-L-1:-1]                     # positions predicting the L GT tokens
        acc = float((lp.argmax(-1) == gt_ids).float().mean())
        nll = float(F.cross_entropy(lp.float(), gt_ids).item())
        return acc, nll

    # ---- train predictor on ASR g ----
    Xtr, ytr = [], []
    for wav, tx in rows[:a.n_train]:
        try:
            _, s, e, L, enc, g, _ = full_pass(wav, tx)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        Xtr.append(enc.float().cpu().numpy()); ytr.append((g - g.mean()) / (g.std() + 1e-6))
    Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
    w = ridge_fit(Xtr, ytr); net = mlp_fit(Xtr, ytr, a.device)
    def mlp_pred(X):
        with torch.no_grad():
            return net(torch.tensor(X, dtype=torch.float32, device=a.device)).squeeze(-1).cpu().numpy()
    print(f"predictor trained on {len(ytr)} tokens", flush=True)

    def akv_score(wav, N, rng):
        out = asr({"array": wav, "sampling_rate": C.TARGET_SR}, return_timestamps="word", chunk_length_s=30)
        sp = [(float(c["timestamp"][0]), float(c["timestamp"][1])) for c in out.get("chunks", [])
              if c.get("timestamp") and c["timestamp"][0] is not None and c["timestamp"][1] is not None]
        dur = len(wav) / C.TARGET_SR; dt = dur / max(N, 1); sc = np.zeros(N)
        for i in range(N):
            t0, t1 = i * dt, (i + 1) * dt
            for (x, y) in sp:
                if t1 > x and t0 < y: sc[i] = 1.0; break
        return sc + rng.random(N) * 1e-3

    methods = ['mlp_select', 'linear_select', 'oracle', 'uniform_pool', 'uniform_sample', 'audiokv', 'random']
    acc = {m: {f: [] for f in fracs} for m in methods}
    nll = {m: {f: [] for f in fracs} for m in methods}
    acc_full = nll_full = total = 0; rng = np.random.default_rng(0)
    for wav, tx in rows[a.n_train:]:
        try:
            inp, s, e, L, enc, g, gt_ids = full_pass(wav, tx)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        if L < 2: continue
        N = e - s; encf = enc.float().cpu().numpy()
        with torch.no_grad():
            fa, fn = metrics(thinker(**inp, use_cache=False, return_dict=True).logits[0], gt_ids, L)
        acc_full += fa; nll_full += fn; total += 1
        sc = {'mlp_select': mlp_pred(encf), 'linear_select': ridge_pred(w, encf), 'oracle': g,
              'uniform_pool': None, 'uniform_sample': None,
              'audiokv': akv_score(wav, N, rng), 'random': rng.random(N)}
        for f in fracs:
            k = max(1, int(N * f))
            for m in methods:
                if m == 'uniform_pool': em = uniform_pool(enc, k)
                elif m == 'uniform_sample': em = uniform_sample(enc, k)
                else: em = sel_emb(enc, np.argsort(sc[m])[-k:])
                last, _ = splice_emb(thinker, inp, em, s, e, L + 1, a.device)
                am, nm = metrics(last, gt_ids, L)
                acc[m][f].append(am); nll[m][f].append(nm)

    print(f"\n==== LibriSpeech ASR (teacher-forced GT, n={total}) ====")
    print(f"full audio: token-acc {acc_full/max(total,1):.3f}  NLL {nll_full/max(total,1):.3f}")
    print("token-acc (higher=better):")
    print("method          " + "  ".join(f"{int(f*100):>4d}%" for f in fracs))
    res = {'full_acc': acc_full/max(total,1), 'full_nll': nll_full/max(total,1), 'n': total, 'fracs': fracs, 'acc': {}, 'nll': {}}
    for m in methods:
        row = [float(np.mean(acc[m][f])) for f in fracs]; res['acc'][m] = row
        print(f"{m:15s} " + "  ".join(f"{v:.3f}" for v in row))
    print("\nNLL (lower=better):")
    for m in methods:
        row = [float(np.mean(nll[m][f])) for f in fracs]; res['nll'][m] = row
        print(f"{m:15s} " + "  ".join(f"{v:.3f}" for v in row))
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=2); print(f"saved {a.out}")


if __name__ == '__main__':
    main()
