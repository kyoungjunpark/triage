"""Transcription calibration grid with real WER from free generation, label-free.

For each clip and (r1,r2) cell the model GENERATES a transcript from the Stage-1+2 kept tokens.
The cell is scored by WER against the model's own full-audio transcript (self-consistency, the
selection signal) and against the reference (gold, a diagnostic that the selection never reads).
The reference is still read for one thing: its word count sets each clip's decode cap,
min(220, max(48, 2.5 * words + 20)) new tokens, for the full-audio and every compressed decode.
The prompt comes from asr_full_matrix.instr_for, a verbatim-transcription instruction; a bare
'Transcribe' prompt lets the Omni models answer conversationally. pick_ops_asr.py picks the
operating points from the saved grid.

Run on GPU: python asr_calib_wer.py --n_cal 50 --n_test 50
"""
import os, sys, json, argparse, string
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker
from asr_nll import load_ls
from probe_learnability import ridge_fit, ridge_pred
# The model can finish the transcript and keep talking ('Human: ...' followed by commentary).
# `clean` cuts that tail, as in asr_full_matrix, so the commentary is not scored as insertions.
from asr_full_matrix import clean as _clean, instr_for as _instr_for, \
    wer as _wer_lang, nz as _nz
import early_cut_validate as ECV
pr = ECV.pct_rank
MODEL = os.environ.get("MODEL_DIR", "Qwen/Qwen2.5-Omni-3B")
SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
       "perceiving auditory and visual inputs, as well as generating text and speech.")
# The grid is the cost driver: every (r1,r2) cell with r2<=r1 is one free decode per clip, so it
# can be set from the environment (AA_R1_GRID, AA_R2_GRID) instead of edited here.
_grid = lambda k, d: [float(x) for x in os.environ.get(k, d).split(',')]
R1_GRID = _grid('AA_R1_GRID', '1.0,0.95,0.90,0.85,0.80,0.70')
R2_GRID = _grid('AA_R2_GRID', '0.95,0.90,0.85,0.80,0.75,0.70,0.65,0.50')

try:
    from whisper.normalizers import EnglishTextNormalizer
    _wn = EnglishTextNormalizer()
    def norm(s):
        return _wn(s or '')
except Exception:
    _norm_tbl = str.maketrans('', '', string.punctuation.replace("'", ''))
    def norm(s):
        return ' '.join((s or '').lower().translate(_norm_tbl).split())
def wer(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    if not r: return 0.0 if not h else 1.0
    d = np.zeros((len(r)+1, len(h)+1), int)
    d[:,0] = np.arange(len(r)+1); d[0,:] = np.arange(len(h)+1)
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i,j] = min(d[i-1,j]+1, d[i,j-1]+1, d[i-1,j-1] + (r[i-1]!=h[j-1]))
    return d[len(r), len(h)] / len(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n_train', type=int, default=40)
    p.add_argument('--n_cal', type=int, default=20)
    p.add_argument('--n_test', type=int, default=20)
    p.add_argument('--g_last', type=int, default=8)
    p.add_argument('--min_sec', type=float, default=6.0)
    p.add_argument('--outdir', default=os.environ.get('RESULTS_DIR', './audio_attn/results'))
    p.add_argument('--data_npz', default=None, help='load segments from npz (wavs/srs/txts) instead of LibriSpeech')
    p.add_argument('--tag', default='librispeech', help='output name tag')
    p.add_argument('--arch', default='qwen2_5', choices=('qwen2_5', 'qwen3'))
    # --cal_offset skips that many eligible clips before the calibration draw. At the default 0
    # the calibration clips can overlap the clips asr_full_matrix.py evaluates; an offset past
    # its evaluation draw makes the two disjoint.
    p.add_argument('--cal_offset', type=int, default=0)
    # --prior_target and --obs_rows must match asr_full_matrix.py, so the grid is measured on the
    # pipeline that is evaluated. Stage-1 target: attention received from the audio rows.
    p.add_argument('--prior_target', default='audio', choices=('audio',))
    p.add_argument('--obs_rows', default='all', choices=('last8', 'all'))
    p.add_argument('--bench', default='librispeech', choices=('librispeech', 'fleurs'))
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    dev = 'cuda'
    _model = os.environ.get('AA_M30B', MODEL) if a.arch == 'qwen3' else MODEL
    proc, thinker, audio_tok = load_thinker(_model, a.arch, dev, attn='eager')
    emb = thinker.get_input_embeddings()
    eos = set(x for x in [proc.tokenizer.eos_token_id,
                          proc.tokenizer.convert_tokens_to_ids('<|im_end|>')] if x is not None and x >= 0)
    if a.data_npz:
        from data_mmsu import _resample
        z = np.load(a.data_npz, allow_pickle=True)
        rows = [(_resample(np.asarray(w, np.float32), int(sr)), str(t), 'en_us')
                for w, sr, t in zip(z['wavs'], z['srs'], z['txts'])]
    elif a.bench == 'fleurs':
        from asr_full_matrix import load_bench as _lb
        rows = _lb('fleurs', a.n_train + a.cal_offset + a.n_cal + a.n_test + 80)
    else:
        rows = [(w, t, 'en_us') for (w, t) in load_ls(a.n_train + a.cal_offset + a.n_cal + a.n_test + 80)]
    train = rows[:a.n_train]
    pool = [r for r in rows[a.n_train:]
            if len(r[0]) / 16000 >= a.min_sec and r[1] and len(_nz(r[1]).split()) >= 3
            ][a.cal_offset:]
    cal, test = pool[:a.n_cal], pool[a.n_cal:a.n_cal + a.n_test]
    print(f"train={len(train)} cal={len(cal)} test={len(test)}", flush=True)

    def build(wav, lang='en_us'):
        conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
                {"role": "user", "content": [{"type": "audio", "audio": wav},
                                             {"type": "text", "text": _instr_for(lang)}]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        if a.arch == 'qwen3':
            inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors='pt',
                       truncation=False, max_length=max(len(wav), 16000),
                       return_attention_mask=True)
        else:
            inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors='pt')
        out = {}
        for k, v in inp.items():
            if torch.is_tensor(v):
                v = v.to(dev)
                if k == 'input_features' and a.arch == 'qwen3':
                    v = v.to(torch.bfloat16)
            out[k] = v
        return out

    def enc_span(inp):
        ids = inp['input_ids'][0]; ap = (ids == audio_tok).nonzero(as_tuple=True)[0]
        s, e = int(ap[0]), int(ap[-1]) + 1
        enc = thinker.get_audio_features(inp['input_features'], feature_attention_mask=inp.get('feature_attention_mask'))
        return ids, s, e, enc

    @torch.no_grad()
    def gen(inp, ids, s, e, enc, sel, mx):
        it = torch.tensor(np.sort(sel), device=dev, dtype=torch.long)
        e0 = emb(ids); seq = torch.cat([e0[:s], enc.index_select(0, it), e0[e:]], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        out = thinker.generate(inputs_embeds=seq, attention_mask=am, max_new_tokens=mx, do_sample=False, num_beams=1)
        return _clean(proc.tokenizer.decode(out[0], skip_special_tokens=True).strip())

    @torch.no_grad()
    def observed_prior(inp, ids, s, e, enc):
        # Prior target g: attention each audio token receives from the audio rows, summed over
        # all layers and heads, on the full-audio pass.
        out = thinker(**inp, output_attentions=True, use_cache=False, return_dict=True)
        g = torch.zeros(e - s, device=dev)
        for att in out.attentions:
            rows = slice(s, e)                      # audio rows: the deployed target
            g += att[0, :, rows, s:e].sum(dim=(0, 1)).float()
        return g.cpu().numpy()

    # ---- train prior ----
    Xtr, ytr = [], []
    for wav, tx, lg in train:
        try:
            inp = build(wav, lg); ids, s, e, enc = enc_span(inp)
            g = observed_prior(inp, ids, s, e, enc)
            Xtr.append(enc.float().cpu().numpy()); ytr.append((g - g.mean()) / (g.std() + 1e-6))
        except Exception as ex:
            torch.cuda.empty_cache(); print("  train err", str(ex)[:60], flush=True)
    w = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr)); print(f"prior on {len(Xtr)} clips", flush=True)

    def eval_clip(wav, tx, lg='en_us'):
        inp = build(wav, lg); ids, s, e, enc = enc_span(inp); N = e - s
        if N < 16: return None
        mx = min(220, max(48, int(2.5 * len(norm(tx).split()) + 20)))
        sc = ridge_pred(w, enc.float().cpu().numpy())
        full_hyp = gen(inp, ids, s, e, enc, np.arange(N), mx)
        cell = {}; hyps = {}
        embeds = emb(ids)
        for r1 in R1_GRID:
            mK = min(N, max(1, int(N * r1)))
            idx1 = np.array(sorted(np.argsort(sc)[-mK:].tolist())); rp = pr(sc[idx1])
            # observed attn on shortlist for PREC
            seqm = torch.cat([embeds[:s], enc[idx1], embeds[e:]], 0).unsqueeze(0)
            amm = torch.ones(seqm.shape[:2], dtype=torch.long, device=dev)
            with torch.no_grad():
                outm = thinker(inputs_embeds=seqm, attention_mask=amm, use_cache=False,
                               output_attentions=True, return_dict=True)
            Lg = a.g_last
            qr = slice(None) if a.obs_rows == 'all' else slice(-Lg, None)
            cum = np.sum([outm.attentions[l][0, :, qr, s:s + mK].sum(dim=1).float().cpu().numpy()
                          for l in range(2)], axis=0)
            obs = pr(cum.sum(0)); conf = pr(cum.mean(0) / (cum.std(0) + 1e-8))
            for r2 in R2_GRID:
                if r2 > r1 + 1e-9: continue
                K = max(1, int(N * r2))
                kept = np.sort(idx1[np.argsort(conf * obs + (1 - conf) * rp)[-K:]])
                hyp = gen(inp, ids, s, e, enc, kept, mx)
                hyps[f"{r1},{r2}"] = hyp
                cell[(r1, r2)] = (_wer_lang(full_hyp, hyp, lg),
                                  _wer_lang(tx, hyp, lg))  # (self-consistency, gold)
        return (_wer_lang(tx, full_hyp, lg), cell,
                {'ref': tx, 'full_hyp': full_hyp, 'cells': hyps, 'lang': lg})

    def run(items, name):
        fulls = []; recs = []; cells = {(r1, r2): {'sc': [], 'gold': []} for r1 in R1_GRID for r2 in R2_GRID if r2 <= r1}
        for i, (wav, tx, lg) in enumerate(items):
            try:
                r = eval_clip(wav, tx, lg)
                if r is None: continue
                fw, cell, rec = r; fulls.append(fw); recs.append(rec)
                for k, (sc, gd) in cell.items():
                    cells[k]['sc'].append(sc); cells[k]['gold'].append(gd)
                if (i + 1) % 5 == 0: print(f"  {name} {i+1}/{len(items)}", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
            except Exception as ex:
                torch.cuda.empty_cache(); print("  err", str(ex)[:80], flush=True)
        m = lambda v: float(np.mean(v)) if v else float('nan')
        return {'full_wer': m(fulls), 'n': len(fulls), 'hyps': recs,
                'sc': {f"{r1},{r2}": m(cells[(r1,r2)]['sc']) for (r1,r2) in cells},
                'gold': {f"{r1},{r2}": m(cells[(r1,r2)]['gold']) for (r1,r2) in cells}}

    cal_r = run(cal, 'cal'); test_r = run(test, 'test')
    out = {'bench': a.tag, 'R1_GRID': R1_GRID, 'R2_GRID': R2_GRID, 'cal': cal_r, 'test': test_r,
           'prior_target': a.prior_target, 'obs_rows': a.obs_rows, 'arch': a.arch,
           'cal_offset': a.cal_offset, 'langs': sorted({r[2] for r in rows}),
           'n_train': a.n_train, 'n_cal': a.n_cal, 'n_test': a.n_test}
    fn = f"{a.outdir}/asr_calib_wer_{a.tag}.json"; json.dump(out, open(fn, 'w'), indent=2)

    print(f"\n==== full-audio WER: cal={cal_r['full_wer']:.3f} test={test_r['full_wer']:.3f} ====")
    print("self-consistency WER (worse of cal/test); pick_ops_asr.py selects from this grid:")
    print("  r1\\r2 " + " ".join(f"{r2:>6}" for r2 in R2_GRID))
    for r1 in R1_GRID:
        row = []
        for r2 in R2_GRID:
            k = f"{r1},{r2}"
            if r2 <= r1 and k in cal_r['sc']:
                row.append(f"{max(cal_r['sc'][k], test_r['sc'][k]):.3f}")
            else: row.append("   -  ")
        print(f"  {r1:>4} " + " ".join(f"{x:>6}" for x in row))
    print("\ngold WER at same cells (test):")
    for r1 in R1_GRID:
        row = [f"{test_r['gold'].get(f'{r1},{r2}', float('nan')):.3f}" if r2 <= r1 else "   -  " for r2 in R2_GRID]
        print(f"  {r1:>4} " + " ".join(f"{x:>6}" for x in row))
    print(f"\nsaved {fn}")


if __name__ == '__main__':
    main()
