"""Light multilingual ASR + S2TT ablation on FLEURS (self-contained: parallel across langs
via shared id, so lang-X audio + en transcription of same id = translation target).
Shows the finding (learned eviction > IBM uniform pooling, ~oracle gap) holds for non-English
ASR and speech-to-English translation. Teacher-forced token-acc, frozen, keep=10%."""
from __future__ import annotations
import os, sys, json, io, glob, argparse
import torch, torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from data_mmsu import _resample
from probe_learnability import ridge_fit, ridge_pred
from ibm_baselines import uniform_pool, sel_emb
from evict_final import splice_emb

FL = os.environ.get("AA_FLEURS", "./audio_attn/data/benchmarks/fleurs")
SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
       "perceiving auditory and visual inputs, as well as generating text and speech.")


def decode(b):
    import soundfile as sf
    try:
        w, sr = sf.read(io.BytesIO(b)); w = np.asarray(w, np.float32)
        if w.ndim > 1: w = w.mean(1)
        return _resample(w, sr)
    except Exception:
        import av
        c = av.open(io.BytesIO(b)); st = c.streams.audio[0]
        r = av.audio.resampler.AudioResampler(format='flt', layout='mono', rate=C.TARGET_SR)
        ch = []
        for fr in c.decode(st):
            o = r.resample(fr); o = o if isinstance(o, list) else [o]
            ch += [x.to_ndarray().reshape(-1) for x in o if x is not None]
        c.close(); return np.concatenate(ch).astype(np.float32)


def load_lang(lang, n=None):
    import pyarrow.parquet as pq
    f = glob.glob(f"{FL}/parquet-data/{lang}/test-*.parquet")[0]
    rows = []
    for b in pq.ParquetFile(f).iter_batches(batch_size=32, columns=["id", "audio", "transcription"]):
        d = b.to_pydict()
        for i, au, tx in zip(d["id"], d["audio"], d["transcription"]):
            rows.append((int(i), au["bytes"], tx))
            if n and len(rows) >= n: return rows
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', required=True)
    p.add_argument('--langs', default='de_de,es_419,fr_fr,cmn_hans_cn')
    p.add_argument('--n_per', type=int, default=40)
    p.add_argument('--n_pred', type=int, default=40)
    p.add_argument('--frac', type=float, default=0.1)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    langs = a.langs.split(',')

    from transformers import (Qwen2_5OmniProcessor,
                              Qwen2_5OmniThinkerForConditionalGeneration)
    proc = Qwen2_5OmniProcessor.from_pretrained(a.model_id)
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        a.model_id, dtype=torch.bfloat16, attn_implementation='eager')
    thinker.requires_grad_(False); thinker.to(a.device).eval()
    audio_tok = thinker.config.audio_token_id

    en = {i: tx for i, _, tx in load_lang("en_us")}      # id -> English (translation target)
    print(f"en ref {len(en)}", flush=True)

    def build(wav, instr, target, device):
        conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
                {"role": "user", "content": [{"type": "audio", "audio": wav},
                                             {"type": "text", "text": instr}]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors='pt')
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        tgt = proc.tokenizer(target, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
        inp['input_ids'] = torch.cat([inp['input_ids'], tgt], 1)
        inp['attention_mask'] = torch.cat([inp['attention_mask'], torch.ones_like(tgt)], 1)
        return inp, tgt.shape[1]

    @torch.no_grad()
    def passg(wav, instr, target, gl):
        inp, L = build(wav, instr, target, a.device)
        if L < 2: return None
        ids = inp['input_ids'][0]; ap = (ids == audio_tok).nonzero(as_tuple=True)[0]
        s, e = int(ap[0]), int(ap[-1]) + 1
        out = thinker(**inp, output_attentions=gl, use_cache=False, return_dict=True)
        enc = thinker.get_audio_features(inp['input_features'], feature_attention_mask=inp.get('feature_attention_mask'))
        g = None
        if gl:
            g = torch.zeros(e - s, device=a.device)
            for att in out.attentions: g += att[0, :, -L:, s:e].sum(dim=(0, 1)).float()
            g = g.cpu().numpy()
        return inp, s, e, L, enc, g, ids[-L:], out.logits[0]

    def acc(logits, tgt, L):
        lp = logits[-L - 1:-1]
        return float((lp.argmax(-1) == tgt).float().mean())

    # ---- train predictor on a few de ASR clips ----
    Xtr, ytr = [], []
    for i, b, tx in load_lang(langs[0], a.n_pred):
        try:
            r = passg(decode(b), "Transcribe the audio.", tx, True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        if r is None: continue
        _, s, e, L, enc, g, _, _ = r
        Xtr.append(enc.float().cpu().numpy()); ytr.append((g - g.mean()) / (g.std() + 1e-6))
    w = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr))
    print(f"predictor on {len(Xtr)} clips", flush=True)

    tasks = [("ASR", "Transcribe the audio.", None), ("S2TT", "Translate the audio into English.", en)]
    methods = ['ours', 'oracle', 'uniform_pool', 'random']
    res = {'frac': a.frac, 'results': {}}
    rng = np.random.default_rng(0)
    for lang in langs:
        data = load_lang(lang, a.n_per + a.n_pred)[a.n_pred if lang == langs[0] else 0:]
        for tname, instr, ref in tasks:
            acc_full = 0; tot = 0; m_acc = {m: 0 for m in methods}
            for i, b, tx in data[:a.n_per]:
                target = tx if ref is None else ref.get(i)
                if not target: continue
                try:
                    r = passg(decode(b), instr, target, True)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); continue
                if r is None: continue
                inp, s, e, L, enc, g, tgt, full_log = r
                N = e - s; encf = enc.float().cpu().numpy()
                acc_full += acc(full_log, tgt, L); tot += 1
                k = max(1, int(N * a.frac))
                sc = {'ours': ridge_pred(w, encf), 'oracle': g, 'random': rng.random(N)}
                for m in methods:
                    if m == 'uniform_pool': em = uniform_pool(enc, k)
                    else: em = sel_emb(enc, np.argsort(sc[m])[-k:])
                    last, _ = splice_emb(thinker, inp, em, s, e, L + 1, a.device)
                    m_acc[m] += acc(last, tgt, L)
                del full_log
            if tot == 0: continue
            key = f"{lang}/{tname}"
            res['results'][key] = {'n': tot, 'full': acc_full / tot,
                                   **{m: m_acc[m] / tot for m in methods}}
            print(f"{key:20s} n={tot:3d} full={acc_full/tot:.3f} "
                  f"ours={m_acc['ours']/tot:.3f} oracle={m_acc['oracle']/tot:.3f} "
                  f"ibm={m_acc['uniform_pool']/tot:.3f} rand={m_acc['random']/tot:.3f}", flush=True)

    if a.out:
        json.dump(res, open(a.out, 'w'), indent=2); print(f"saved {a.out}")


if __name__ == '__main__':
    main()
