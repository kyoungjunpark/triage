"""Cross-type universal prior: one ridge fit on a pool of task types (speech MCQ, ASR, sound).

This is also the fitter for the frozen Stage-1 prior:
  * --prior_target audio : the Eq. (1) target, audio->audio attention summed over all layers
                           and heads, z-scored per clip.
  * fit clips            : for MCQ types, the FIT_N[type] fit clips of msweep_mcq.standard_split,
                           which every evaluation script excludes from its eval set.
Saves $RESULTS_DIR/universal_prior_{arch}_{prior_target}.npy (the pooled prior) and
$RESULTS_DIR/cross_type_universal_{arch}.json (held-out rho of the pooled, per-type and
leave-one-type-out priors).
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker
from probe_learnability import ridge_fit, ridge_pred, spearman
from msweep_mcq import load_race, load_mmsu, load_dream, build_seq, FIT_N, standard_split
MCQ = {'race': load_race, 'mmsu': load_mmsu, 'dream': load_dream}

@torch.no_grad()
def _audio_rows_g(thinker, pf, enc, tr, s, dev):
    """Deployed Stage-1 target: audio->audio attention over all layers and heads."""
    seq = torch.cat([pf, enc, tr], 0).unsqueeze(0)
    am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
    out = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, return_dict=True,
                  output_attentions=True)
    e = s + enc.shape[0]
    v = np.sum([x[0, :, s:e, s:e].sum(dim=(0, 1)).float().cpu().numpy() for x in out.attentions], 0)
    del out; torch.cuda.empty_cache()
    return v

_RB_SPLIT = {}

def get_wavs(t, data_root, ntr, nte):
    # MCQ types go through standard_split so the fit clips here are EXACTLY the clips every
    # downstream table excludes from its eval set. Do not reimplement the split.
    if t in MCQ:
        tr, te = standard_split(t, data_root, MCQ)
        _RB_SPLIT[t] = {'fit': [it.get('rb_key') for it in tr], 'test': [it.get('rb_key') for it in te][:nte]}
        return [it['wav'] for it in tr], [it['wav'] for it in te][:nte]
    if t == 'librispeech':
        from asr_nll import load_ls; d = load_ls(ntr + nte)
        ws = [(x[0] if isinstance(x, (list, tuple)) else getattr(x, 'wav', x)) for x in d]
        return ws[:ntr], ws[ntr:ntr + nte]
    if t in ('mmar', 'mmau05'):   # whole benchmark, one seed-0 permutation: fit, then test
        from msweep_mcq import load_mmar, load_mmau05
        items, _ = (load_mmar if t == 'mmar' else load_mmau05)(data_root, 10 ** 6, 0)
        order = np.random.default_rng(0).permutation(len(items))
        _RB_SPLIT[t] = {'fit': [items[i]['rb_key'] for i in order[:ntr]],
                        'test': [items[i]['rb_key'] for i in order[ntr:ntr + nte]],
                        'test_task': [items[i].get('task') for i in order[ntr:ntr + nte]]}
        ws = [items[i]['wav'] for i in order]; return ws[:ntr], ws[ntr:ntr + nte]
    if t == 'mmau':
        from mmau_evict import load_mmau; d = load_mmau(ntr + nte)
        ws = [r.audio for r in d]; return ws[:ntr], ws[ntr:ntr + nte]
    raise ValueError(t)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--types', default='race,mmsu,dream,librispeech')
    p.add_argument('--model_id', required=True); p.add_argument('--arch', default='qwen2_5'); p.add_argument('--device', default='cuda')
    p.add_argument('--data_root', default=os.environ.get('AA_DATA_ROOT', './audio_attn/data'))
    p.add_argument('--n_train', type=int, default=150,
                   help='fallback fit size for types absent from FIT_N')
    p.add_argument('--n_test', type=int, default=60)
    p.add_argument('--max_sec', type=float, default=45)
    # Stage-1 target: audio->audio attention (Eq. 1). Also names the output file.
    p.add_argument('--prior_target', default='audio', choices=['audio'])
    p.add_argument('--dump_feats', default='',
                   help='also write the pooled per-clip (e_i, g_i) training pairs here as .npz, '
                        'so alternative prior objectives can be fit offline on CPU without re-running '
                        'the encoder (the deployed prior is a ridge REGRESSION on g, but the deployed '
                        'objective is top-K set quality -- those are not the same loss).')
    a = p.parse_args(); dev = a.device; types = a.types.split(',')
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn='eager')
    GQ = 'Describe what you hear in the audio.'; GO = ['one', 'two', 'three', 'four']

    def encg(wav):
        if a.max_sec > 0 and len(wav) > int(a.max_sec * 16000): wav = wav[:int(a.max_sec * 16000)]
        it = {'wav': wav, 'q': GQ, 'opts': GO, 'gold': 'A'}
        pf, enc, tr, s, _ = build_seq(proc, thinker, audio_tok, it, dev, a.arch)
        g = _audio_rows_g(thinker, pf, enc, tr, s, dev)
        return enc.float().cpu().numpy(), ((g - g.mean()) / (g.std() + 1e-6))

    TR, TE, ok = {}, {}, []
    for t in types:
        try:
            _ntr = FIT_N.get(t) or a.n_train   # the overlay's FIT_N holds 0 for mmar/mmau05
            trw, tew = get_wavs(t, a.data_root, _ntr, a.n_test)
        except Exception as ex:
            print(f'SKIP {t}: {str(ex)[:80]}', flush=True); continue
        trg, teg = [], []
        for w in trw:
            try: trg.append(encg(w))
            except Exception: torch.cuda.empty_cache()
        for w in tew:
            try: teg.append(encg(w))
            except Exception: torch.cuda.empty_cache()
        if len(trg) >= 5 and len(teg) >= 5:
            TR[t] = trg; TE[t] = teg; ok.append(t); print(f'{t}: train {len(trg)} test {len(teg)}', flush=True)
        else:
            print(f'SKIP {t}: too few ({len(trg)}/{len(teg)})', flush=True)

    # universal prior = ridge on pooled train across all ok types; per-type priors
    wU = ridge_fit(np.concatenate([x for t in ok for x, _ in TR[t]]),
                   np.concatenate([y for t in ok for _, y in TR[t]]))
    wD = {t: ridge_fit(np.concatenate([x for x, _ in TR[t]]), np.concatenate([y for _, y in TR[t]])) for t in ok}
    if a.dump_feats:
        _X = [x for t in ok for x, _ in TR[t]]
        _Y = [y for t in ok for _, y in TR[t]]
        _T = [t for t in ok for _ in TR[t]]
        np.savez_compressed(a.dump_feats, n_clips=len(_X),
                            lens=np.array([len(x) for x in _X]),
                            X=np.concatenate(_X).astype(np.float32),
                            y=np.concatenate(_Y).astype(np.float32),
                            types=np.array(_T))
        print('dumped', len(_X), 'clips of (e,g) ->', a.dump_feats, flush=True)

    RD0 = os.environ.get('RESULTS_DIR', './audio_attn/results')
    os.makedirs(RD0, exist_ok=True)
    _pf = f'{RD0}/universal_prior_{a.arch}_{a.prior_target}.npy'
    np.save(_pf, wU); print('saved frozen universal prior ->', _pf, '| fit on',
            sum(len(TR[t]) for t in ok), 'clips across', ok, flush=True)
    print(f'priors fit; universal pooled over {ok}', flush=True)

    # leave-one-TYPE-out priors: pool over all types EXCEPT t (true zero-shot to an unseen type)
    wZ = {}
    for t in ok:
        others = [o for o in ok if o != t]
        if others:
            wZ[t] = ridge_fit(np.concatenate([x for o in others for x, _ in TR[o]]),
                              np.concatenate([y for o in others for _, y in TR[o]]))
    out = {'types': ok, 'arch': a.arch, 'res': {}}
    for t in ok:
        ru, rd, rz = [], [], []
        for enc, g in TE[t]:
            ru.append(spearman(ridge_pred(wU, enc), g))
            rd.append(spearman(ridge_pred(wD[t], enc), g))
            if t in wZ: rz.append(spearman(ridge_pred(wZ[t], enc), g))
        m = lambda v: float(np.mean(v)) if v else float('nan')
        ruA, rdA = np.array(ru), np.array(rd); rzA = np.array(rz) if rz else np.array([])
        se = lambda v: float(np.std(v)/max(len(v)**0.5,1)) if len(v) else float('nan')
        dud = ruA - rdA  # paired universal - in-domain
        duz = (ruA - rzA) if len(rzA)==len(ruA) else np.array([])  # universal - zeroshot
        out['res'][t] = {'n': len(ru), 'rho_universal': m(ru), 'rho_indomain': m(rd), 'rho_zeroshot': m(rz),
                         'se_universal': se(ruA), 'se_indomain': se(rdA), 'se_zeroshot': se(rzA),
                         'delta_ud': float(dud.mean()), 'se_delta_ud': se(dud),        # paired univ vs in-domain
                         'delta_uz': (float(duz.mean()) if len(duz) else float('nan')), 'se_delta_uz': se(duz),
                         'per_clip': {'universal': [float(x) for x in ru], 'indomain': [float(x) for x in rd],
                                      'zeroshot': [float(x) for x in rz]}}   # for paired tests
        r=out['res'][t]; dud=r['delta_ud']; sud=r['se_delta_ud']
        sig='**' if abs(dud)>2*sud else ('*' if abs(dud)>sud else '')
        print(f'[{t}] n={len(ru)}  univ {m(ru):.3f}+-{se(ruA):.3f}  in-dom {m(rd):.3f}+-{se(rdA):.3f}  zeroshot {m(rz):.3f}  | d(u-d) {dud:+.3f}+-{sud:.3f} {sig}', flush=True)
    RD = os.environ.get('RESULTS_DIR', './audio_attn/results')
    out['rb'] = {'split': _RB_SPLIT, 'n_test': a.n_test, 'n_train_fallback': a.n_train, 'max_sec': a.max_sec,
                 'fit_n': {t: (FIT_N.get(t) or a.n_train) for t in ok}, 'model_id': a.model_id}
    os.makedirs(RD, exist_ok=True); json.dump(out, open(f'{RD}/cross_type_universal_{a.arch}.json', 'w'))
    print(f'saved cross_type_universal_{a.arch}.json')

if __name__ == '__main__': main()
