"""Full Triage pipeline on Qwen2-Audio-7B-Instruct (a NON-Qwen-Omni architecture:
Whisper-style audio encoder + Qwen2-7B thinker, HF-native). Extracts per-token projected
audio embeds e_i (audio_tower->multi_modal_projector), the thinker's text->audio attention g,
fits the Stage-1 ridge, and free-decodes LibriSpeech WER for
full / pool / random / VAD / Stage-1(K) / Stage-1+2(PREC) / FastV. Mirrors asr_full_matrix.py."""
import os, sys, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asr_nll import load_ls
from probe_learnability import ridge_fit, ridge_pred
from whisper.normalizers import EnglishTextNormalizer
nz = EnglishTextNormalizer()
MODEL = os.environ.get("AA_QWEN2AUDIO", "Qwen/Qwen2-Audio-7B-Instruct")   # our runs: revision 0a095220c30b7b31434169c3086508ef3ea5bf0a
INSTR = "Transcribe the English audio into text. Output only the words."

def pr(x):
    o = np.argsort(np.argsort(x)); return o / max(len(x) - 1, 1)
def clean(h):
    h = h or ''
    for m in ['\n', '<|im_end|>', 'assistant']:
        i = h.find(m)
        if i >= 0: h = h[:i]
    return h.strip()
def wer(ref, hyp):
    r, h = nz(ref).split(), nz(clean(hyp)).split()
    if not r: return 0.0
    prev = list(range(len(h)+1))
    for i in range(1, len(r)+1):
        cur = [i] + [0]*len(h)
        for j in range(1, len(h)+1):
            cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+(r[i-1] != h[j-1]))
        prev = cur
    return prev[len(h)]/len(r)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n_train', type=int, default=40); p.add_argument('--n_test', type=int, default=100)
    p.add_argument('--keeps', default='0.65,0.35'); p.add_argument('--r1', type=float, default=0.85)
    p.add_argument('--g_last', type=int, default=8); p.add_argument('--min_sec', type=float, default=4.0)
    p.add_argument('--model_id', default=MODEL,
                   help='HF model id or local snapshot dir')
    p.add_argument('--rows', default='last8', choices=('last8', 'audio'),
                   help="query rows the importance target is read from: 'audio' = "
                        "audio->audio rows (the deployed convention); 'last8' = the "
                        'trailing g_last chat-template rows.')
    p.add_argument('--out', default='./audio_attn/results/qwen2audio_asr.json')
    a = p.parse_args(); dev = 'cuda'; keeps = [float(x) for x in a.keeps.split(',')]
    from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model_id)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(a.model_id, dtype=torch.bfloat16, attn_implementation='eager')
    model.requires_grad_(False); model.to(dev).eval()
    ATOK = model.config.audio_token_index
    emb = model.get_input_embeddings()

    def build(wav):
        conv = [{"role": "user", "content": [{"type": "audio", "audio_url": "x.wav"}, {"type": "text", "text": INSTR}]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors='pt')
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}

    @torch.no_grad()
    def audio_feats(inp):
        # replicate Qwen2AudioForConditionalGeneration.forward audio path
        amask = inp.get('feature_attention_mask')
        afl, aol = model.audio_tower._get_feat_extract_output_lengths(amask.sum(-1))
        ao = model.audio_tower(inp['input_features'],
                               attention_mask=torch.arange(inp['input_features'].shape[-1], device=dev)[None, :] < (amask.sum(-1)[:, None]) if amask is not None else None)
        feats = model.multi_modal_projector(ao.last_hidden_state)  # [1, T, H]
        m = torch.arange(feats.shape[1], device=dev)[None, :] < aol[:, None]
        return feats[m]  # [Naudio, H]

    @torch.no_grad()
    def gpass(wav):
        inp = build(wav); ids = inp['input_ids'][0]
        pos = (ids == ATOK).nonzero(as_tuple=True)[0]; s, e = int(pos[0]), int(pos[-1])+1
        e_feats = audio_feats(inp); N = e_feats.shape[0]
        if N != e-s: N = min(N, e-s)
        out = model(**inp, output_attentions=True, use_cache=False, return_dict=True)
        g = torch.zeros(N, device=dev); obs2 = torch.zeros(N, device=dev)
        for l, att in enumerate(out.attentions):
            qrows = slice(s, s + N) if a.rows == 'audio' else slice(att.shape[2] - a.g_last, att.shape[2])
            aw = att[0, :, qrows, s:s+N].sum(dim=(0, 1)).float(); g += aw
            if l < 2: obs2 += aw
        return g.cpu().numpy(), obs2.cpu().numpy(), e_feats[:N], ids, s, e, N

    @torch.no_grad()
    def gen(ids, s, e, sub_embed, mx):
        ev = emb(ids); seq = torch.cat([ev[:s], sub_embed, ev[e:]], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        o = model.language_model.generate(inputs_embeds=seq, attention_mask=am, max_new_tokens=mx, do_sample=False, num_beams=1)
        return clean(proc.tokenizer.decode(o[0], skip_special_tokens=True))

    rows = load_ls(a.n_train + a.n_test + 120)
    rows = [(w, t) for (w, t) in rows if len(w)/16000 >= a.min_sec and t and len(nz(t).split()) >= 3]
    train, test = rows[:a.n_train], rows[a.n_train:a.n_train+a.n_test]
    print(f"train={len(train)} test={len(test)} ATOK={ATOK}", flush=True)

    Xtr, ytr = [], []
    for wav, tx in train:
        try:
            g, _, e_feats, _, _, _, _ = gpass(wav)
            Xtr.append(e_feats.float().cpu().numpy()); ytr.append((g - g.mean())/(g.std()+1e-6))
        except Exception as ex: torch.cuda.empty_cache(); print("train err", str(ex)[:80], flush=True)
    w = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr))
    tr_rho = float(np.mean([__import__('probe_learnability').spearman(ridge_pred(w, x), y) for x, y in zip(Xtr, ytr)]))
    print(f"prior fit on {len(Xtr)}; train rho~{tr_rho:.3f}", flush=True)

    METH = ['full', 'pool', 'random', 'vad', 's1', 's12', 'fastv', 'trueg']
    acc = {f'{m}_{k}': [] for m in METH for k in keeps}; acc['full'] = []
    rng = np.random.default_rng(0); rhos = []
    for ti, (wav, tx) in enumerate(test):
        try:
            g, obs2, e_feats, ids, s, e, N = gpass(wav)
            if N < 16: continue
            ef = e_feats.float().cpu().numpy(); sc = ridge_pred(w, ef)
            rhos.append(__import__('probe_learnability').spearman(sc, (g-g.mean())/(g.std()+1e-6)))
            wavd = wav; bt = (np.arange(N)*len(wavd)/N).astype(int); bt2 = ((np.arange(N)+1)*len(wavd)/N).astype(int)
            rms = np.array([float(np.sqrt(np.mean(wavd[x:y]**2)+1e-12)) for x, y in zip(bt, bt2)])
            mx = min(150, max(30, int(2*len(nz(tx).split())+10)))
            mK = min(N, max(2, int(N*a.r1))); idx1 = np.sort(np.argsort(sc)[-mK:])
            ev = emb(ids); seqm = torch.cat([ev[:s], e_feats[idx1], ev[e:]], 0).unsqueeze(0)
            am = torch.ones(seqm.shape[:2], dtype=torch.long, device=dev)
            om = model.language_model(inputs_embeds=seqm, attention_mask=am, output_attentions=True, use_cache=False, return_dict=True)
            _qr = (slice(s, s + mK) if a.rows == 'audio'
                   else slice(om.attentions[0].shape[2] - a.g_last, om.attentions[0].shape[2]))
            cum = np.sum([om.attentions[l][0, :, _qr, s:s+mK].sum(dim=1).float().cpu().numpy() for l in range(2)], axis=0)
            obsS = pr(cum.sum(0)); conf = pr(cum.mean(0)/(cum.std(0)+1e-8)); rp = pr(sc[idx1])
            def E(idx): return e_feats.index_select(0, torch.tensor(np.sort(idx), device=dev, dtype=torch.long))
            def poolE(K):
                grp = np.array_split(np.arange(N), K); return torch.stack([e_feats[gi].mean(0) for gi in grp if len(gi)]).to(e_feats.dtype)
            fh = gen(ids, s, e, e_feats, mx); acc['full'].append(wer(tx, fh))
            for k in keeps:
                K = max(1, int(N*k))
                sel = {'random': rng.choice(N, size=K, replace=False), 'vad': np.argsort(rms)[-K:],
                       's1': np.argsort(sc)[-K:], 's12': idx1[np.argsort(conf*obsS+(1-conf)*rp)[-K:]],
                       'fastv': np.argsort(obs2)[-K:], 'trueg': np.argsort(g)[-K:]}
                for m, ix in sel.items():
                    acc[f'{m}_{k}'].append(wer(tx, gen(ids, s, e, E(ix), mx)))
                acc[f'pool_{k}'].append(wer(tx, gen(ids, s, e, poolE(K), mx)))
            if (ti+1) % 5 == 0: print(f"  {ti+1}/{len(test)} N={N} rho~{np.mean(rhos):.3f}", flush=True)
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); print("OOM", ti, flush=True)
        except Exception as ex: torch.cuda.empty_cache(); print("err", str(ex)[:100], flush=True)
    m = lambda v: float(np.mean(v)) if v else float('nan')
    out = {'model': 'qwen2-audio-7b', 'n': len(acc['full']), 'r1': a.r1, 'keeps': keeps,
           'rows': a.rows, 'model_id': a.model_id, 'n_train': len(Xtr),
           'test_rho': m(rhos), 'wer': {k: m(v) for k, v in acc.items()}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, 'w'), indent=2)
    print("test_rho=%.3f" % m(rhos))
    print("full=%.3f" % m(acc['full']))
    for k in keeps:
        print("keep %.2f: " % k + " ".join("%s=%.3f" % (x, m(acc[f'{x}_{k}'])) for x in ['pool', 'random', 'vad', 's1', 'fastv', 's12', 'trueg']))
    print("saved", a.out)

if __name__ == '__main__': main()
