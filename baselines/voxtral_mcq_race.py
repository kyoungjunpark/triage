"""Long-audio MCQ (RACE, 30-130 s) on Voxtral-Mini-3B.

Why this and not more long-form ASR: Voxtral's transcription decoder is trained on <=30 s and stops
early on 60 s windows (it emits ~60% of the reference), so long-form WER measures that limitation
rather than our selection. Long-audio *understanding* is the workload Voxtral actually supports, and
it is also the workload our method targets: minutes of audio in, one token out, so prefill dominates.

Protocol follows the Qwen MCQ pipeline (msweep_ablation.py): Stage-1 target from audio->audio
attention summed over all layers, gold accuracy from the option-letter logits at the last
position, selection is prompt-only (deployable).
"""
import os, sys, json, math, argparse, tempfile
import numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_learnability import ridge_fit, ridge_pred, spearman
MODEL = os.environ.get("AA_VOXTRAL", "mistralai/Voxtral-Mini-3B-2507")
DATA = os.environ.get("AA_DATA", os.environ.get("AA_DATA_ROOT", "./audio_attn/data"))


def pr(x):
    o = np.argsort(np.argsort(x)); return o / max(len(x) - 1, 1)


def softmax_rows(x):
    x = x - x.max(axis=1, keepdims=True); ex = np.exp(x)
    return ex / (ex.sum(axis=1, keepdims=True) + 1e-12)


def hr_score(cap, n, start, hq, hkv, hd):
    """Uniform-head content QK after removing RoPE (HeadRouter's debiasing lever)."""
    q = cap['q'][0].float().cpu().numpy(); k = cap['k'][0].float().cpu().numpy()
    end = start + n
    qh = q.reshape(q.shape[0], hq, hd); kh = k.reshape(k.shape[0], hkv, hd)
    group = max(1, hq // hkv); per_head = np.zeros((hq, n))
    for h in range(hq):
        logits = (qh[end:, h] @ kh[start:end, h // group].T) / math.sqrt(hd)
        per_head[h] = softmax_rows(logits).mean(axis=0)
    return per_head.mean(axis=0)


@torch.no_grad()
def hr_all_torch(caps, n, start, hq, hkv, hd, layer_ids):
    """No-RoPE debiased text->audio attention summed over `layer_ids` (torch, on device).

    The L=1 variant follows HeadRouter; summing over ALL layers instead matches how the original
    target g is defined (all-layer attention mass), so the two make a clean ablation of the target.
    """
    end = start + n; tot = None
    for li in layer_ids:
        c = caps.get(li)
        if not c or 'q' not in c or 'k' not in c: continue
        q = c['q'][0].float(); k = c['k'][0].float(); T = q.shape[0]
        if T <= end: continue
        qh = q.view(T, hq, hd)[end:]
        kh = k.view(T, hkv, hd)[start:end]
        kk = kh.repeat_interleave(max(1, hq // hkv), dim=1)
        logits = torch.einsum('qhd,nhd->hqn', qh, kk) / math.sqrt(hd)
        v = logits.softmax(-1).mean(1).mean(0)
        tot = v if tot is None else tot + v
    return tot.float().cpu().numpy() if tot is not None else None


def load_race(n_train_art, n_test, test_offset=0):
    AM = os.path.join(DATA, 'audiomarathon', 'race_audio')
    b = json.load(open(os.path.join(AM, 'race_benchmark.json')))
    b = [it for it in b if os.path.exists(os.path.join(AM, it['audio_path']))]
    arts = sorted({it['audio_path'] for it in b})
    train_set = set(arts[:n_train_art])
    def mk(it):
        try:
            wav, sr = sf.read(os.path.join(AM, it['audio_path']))
        except Exception:
            return None
        wav = np.asarray(wav, np.float32)
        if wav.ndim > 1: wav = wav.mean(1)
        if sr != 16000:
            import scipy.signal as ss
            wav = ss.resample_poly(wav, 16000, sr).astype(np.float32)
        return {'wav': wav, 'q': it['question'], 'opts': it['options'], 'gold': it['answer'].strip()[0]}
    train = [x for x in (mk(it) for it in b if it['audio_path'] in train_set) if x][:max(40, n_train_art)]
    rest = [it for it in b if it['audio_path'] not in train_set]
    test = [x for x in (mk(it) for it in rest[test_offset:test_offset + n_test + 20]) if x][:n_test]
    return train, test


def strat_topk(sc, K, S):
    """Budget-proportional top-K within S equal time bins.

    Plain top-K collapses temporal coverage: on RACE the prior's top tokens cluster in
    speech-dense regions and whole minutes of the article are dropped, which is why uniform
    baselines (random, pool) beat prior top-K there. Stratifying restores coverage at zero
    parameter and zero compute cost, keeping the prior's ranking *within* each bin.
    """
    sc = np.asarray(sc, float); N = len(sc)
    S = max(1, min(S, K))
    bins = np.array_split(np.arange(N), S)
    sel = []
    for b in bins:
        p = min(len(b), max(1, int(round(K * len(b) / N))))
        sel.append(b[np.argsort(sc[b])[-p:]])
    sel = np.concatenate(sel)
    if len(sel) > K:
        sel = sel[np.argsort(sc[sel])[-K:]]
    elif len(sel) < K:
        rest = np.setdiff1d(np.arange(N), sel)
        if len(rest):
            sel = np.concatenate([sel, rest[np.argsort(sc[rest])[-(K - len(sel)):]]])
    return np.sort(sel)


def load_bench(bench, n_train_art, n_test, test_offset=0):
    if bench == 'dream':
        from msweep_mcq import load_dream
        tr, te = load_dream(DATA, max(40, n_train_art), test_offset + n_test + 20)
        return tr, te[test_offset:test_offset + n_test]
    return load_race(n_train_art, n_test, test_offset)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n_train_art', type=int, default=25); p.add_argument('--n_test', type=int, default=100)
    p.add_argument('--test_offset', type=int, default=0)
    p.add_argument('--bench', default='race', choices=('race', 'dream'))
    p.add_argument('--strat_bins', type=int, default=16,
                   help='time bins for the stratified variants (coverage-preserving top-K)')
    p.add_argument('--keeps', default='0.65,0.5,0.35'); p.add_argument('--r1', type=float, default=0.85)
    p.add_argument('--g_last', type=int, default=8); p.add_argument('--L', type=int, default=2)
    # Stage-1 target: the deployed audio-row target only (see the README).
    p.add_argument('--prior_target', default='audio', choices=['audio'])
    p.add_argument('--obs_rows', default='all', choices=['last8', 'all'])
    p.add_argument('--model_id', default=MODEL)
    p.add_argument('--only', default='', help='comma-separated per-keep methods (full always scored)')
    p.add_argument('--out', default='./audio_attn/results/voxtral_race_mcq.json')
    a = p.parse_args(); dev = 'cuda'; keeps = [float(x) for x in a.keeps.split(',')]
    only = set(x for x in a.only.split(',') if x) or None

    from transformers import VoxtralForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model_id)
    model = VoxtralForConditionalGeneration.from_pretrained(a.model_id, dtype=torch.bfloat16,
                                                            attn_implementation='eager')
    model.requires_grad_(False); model.to(dev).eval()
    ATOK = model.config.audio_token_id
    emb = model.get_input_embeddings(); LM = model.language_model
    decoder = LM.get_decoder() if hasattr(LM, 'get_decoder') else LM
    layers = decoder.layers
    attn = layers[min(1, len(layers) - 1)].self_attn
    hq = model.config.text_config.num_attention_heads
    hkv = model.config.text_config.num_key_value_heads
    hd = getattr(model.config.text_config, 'head_dim', None) or attn.q_proj.out_features // hq
    cap = {}
    attn.q_proj.register_forward_hook(lambda _m, _i, o: cap.__setitem__('q', o.detach()))
    attn.k_proj.register_forward_hook(lambda _m, _i, o: cap.__setitem__('k', o.detach()))
    caps = {}                      # per-layer Q/K, for the all-layer no-RoPE target
    def _mk(li, which):
        def h(_m, _i, o): caps.setdefault(li, {})[which] = o.detach()
        return h
    for _li, _lay in enumerate(layers):
        _lay.self_attn.q_proj.register_forward_hook(_mk(_li, 'q'))
        _lay.self_attn.k_proj.register_forward_hook(_mk(_li, 'k'))
    ALL_L = list(range(len(layers)))
    tok = proc.tokenizer
    tmpd = tempfile.mkdtemp()

    def cand_ids(letters):
        d = {}
        for L in letters:
            ids = set()
            for s in (L, ' ' + L, L + '.', L + ')'):
                t = tok(s, add_special_tokens=False)['input_ids']
                if t: ids.add(t[0])
            d[L] = sorted(ids)
        return d

    def qtext(it):
        letters = [chr(ord('A') + i) for i in range(len(it['opts']))]
        opts = '\n'.join('%s. %s' % (L, o) for L, o in zip(letters, it['opts']))
        return ('Listen to the audio and answer the question.\n%s\n%s\n'
                'Answer with the letter of the correct option only.' % (it['q'], opts)), letters

    def build(it):
        fn = os.path.join(tmpd, 'a.wav'); sf.write(fn, it['wav'], 16000)
        txt, letters = qtext(it)
        conv = [{'role': 'user', 'content': [{'type': 'audio', 'path': fn}, {'type': 'text', 'text': txt}]}]
        inp = proc.apply_chat_template(conv, return_tensors='pt')
        inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
        if inp['input_features'].dtype != torch.bfloat16:
            inp['input_features'] = inp['input_features'].to(torch.bfloat16)
        return inp, letters

    def lg_of(out):
        if hasattr(out, 'logits') and out.logits is not None: return out.logits[0, -1]
        return LM.lm_head(out.last_hidden_state)[0, -1]

    @torch.no_grad()
    def fullpass(inp):
        """One eager forward over the full prompt: audio embeds, all-layer g, L<2 observed, no-RoPE."""
        ids = inp['input_ids'][0]
        pos = (ids == ATOK).nonzero(as_tuple=True)[0]; s, e = int(pos[0]), int(pos[-1]) + 1
        e_all = model.get_audio_embeds(inp['input_features'])
        if e_all.dim() == 3: e_all = e_all.reshape(-1, e_all.shape[-1])
        N = min(e - s, e_all.shape[0]); e_feats = e_all[:N]
        out = model(**inp, output_attentions=True, use_cache=False, return_dict=True)
        g = torch.zeros(N, device=dev); obs2 = torch.zeros(N, device=dev)
        gdeep = torch.zeros(N, device=dev); nL = len(out.attentions)
        for li, att in enumerate(out.attentions):
            _tr = slice(s, s + N) if a.prior_target == 'audio' else slice(-a.g_last, None)
            v = att[0, :, _tr, s:s + N].sum(dim=(0, 1)).float(); g += v
            if li < a.L: obs2 += v
            if li >= nL // 2: gdeep += v
        lg = lg_of(out).float().cpu()
        hr = hr_score(cap, N, s, hq, hkv, hd)
        hra = hr_all_torch(caps, N, s, hq, hkv, hd, ALL_L)
        del out; torch.cuda.empty_cache()
        return g.cpu().numpy(), obs2.cpu().numpy(), hr, e_feats, ids, s, e, N, lg, hra, gdeep.cpu().numpy()

    @torch.no_grad()
    def score(ids, s, e, sub):
        ev = emb(ids); seq = torch.cat([ev[:s], sub, ev[e:]], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        return lg_of(LM(inputs_embeds=seq, attention_mask=am, use_cache=False, return_dict=True)).float().cpu()

    @torch.no_grad()
    def shortlist_obs(ids, s, e, sub, mK):
        ev = emb(ids); seq = torch.cat([ev[:s], sub, ev[e:]], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        o = LM(inputs_embeds=seq, attention_mask=am, output_attentions=True, use_cache=False, return_dict=True)
        _os = slice(s, s + mK) if a.obs_rows == 'all' else slice(-a.g_last, None)
        cum = np.sum([o.attentions[l][0, :, _os, s:s + mK].sum(dim=1).float().cpu().numpy()
                      for l in range(a.L)], axis=0)
        hs = hr_score(cap, mK, s, hq, hkv, hd)
        del o; torch.cuda.empty_cache()
        return cum, hs

    def pick(lg, cids, letters):
        sc = np.array([max((lg[t].item() for t in cids[L]), default=-1e9) for L in letters])
        return letters[int(np.argmax(sc))]

    train, test = load_bench(a.bench, a.n_train_art, a.n_test, a.test_offset)
    print('train=%d test=%d offset=%d' % (len(train), len(test), a.test_offset), flush=True)

    # Two priors from the SAME forward passes, differing only in the target:
    #   w   : raw all-layer prompt-read attention g   (the Qwen recipe)
    #   whr : the layer-1 no-RoPE debiased score      (distilling the selector that actually
    #         works on this architecture into a pre-thinker predictor, still label-free)
    def _z(x):
        x = np.asarray(x, float); return (x - x.mean()) / (x.std() + 1e-9)
    TGT = ['g', 'early', 'deep', 'hrL1', 'hrall']
    Xtr = []; Y = {t: [] for t in TGT}
    for it in train:
        try:
            inp, _ = build(it)
            g, obs2t, hrN, ef, _, _, _, N, _, hraN, gdp = fullpass(inp)
            Xtr.append(ef.float().cpu().numpy())
            for t, v in zip(TGT, [g, obs2t, gdp, hrN, hraN]): Y[t].append(_z(v))
        except Exception as ex:
            torch.cuda.empty_cache(); print('train err', str(ex)[:90], flush=True)
    X = np.concatenate(Xtr)
    W = {t: ridge_fit(X, np.concatenate(Y[t])) for t in TGT}
    w, whr, wha = W['g'], W['hrL1'], W['hrall']
    print('priors fit on %d clips; targets: %s' % (len(Xtr), ', '.join(TGT)), flush=True)

    METH = ['pool', 'random', 'vad', 's1', 'fastvN', 'headrouter', 'fastvS', 's12', 's12_hrprec',
            's1hr', 's1_strat', 's1hr_strat', 's12hr_prior', 's12hr_prior_strat',
            'headrouter_all', 's1hrall', 's12hrall_prior',
            'gtop', 'gdeeptop', 's1early', 's1deep']
    acc = {'%s_%s' % (m, k): [] for m in METH for k in keeps}; acc['full'] = []
    rng = np.random.default_rng(0); rhos = []; rhos_hr = []; rhos_ha = []; recs = []
    RHO = {t: [] for t in TGT}
    for ti, it in enumerate(test):
        try:
            inp, letters = build(it); cids = cand_ids(letters)
            g, obs2, hrN, e_feats, ids, s, e, N, lgf, hraN, gdp = fullpass(inp)
            if N < 16: continue
            ef = e_feats.float().cpu().numpy(); sc = ridge_pred(w, ef)
            schr = ridge_pred(whr, ef)          # pre-thinker predictor of no-RoPE@L1
            scha = ridge_pred(wha, ef)          # pre-thinker predictor of no-RoPE@all-layers
            rhos.append(spearman(sc, (g - g.mean()) / (g.std() + 1e-6)))
            rhos_hr.append(spearman(schr, np.asarray(hrN, float)))
            if hraN is not None: rhos_ha.append(spearman(scha, np.asarray(hraN, float)))
            SC = {t: ridge_pred(W[t], ef) for t in TGT}
            for t, v in zip(TGT, [g, obs2, gdp, hrN, hraN]):
                if v is not None: RHO[t].append(spearman(SC[t], np.asarray(v, float)))
            bt = (np.arange(N) * len(it['wav']) / N).astype(int)
            bt2 = ((np.arange(N) + 1) * len(it['wav']) / N).astype(int)
            rms = np.array([float(np.sqrt(np.mean(it['wav'][x:y] ** 2) + 1e-12)) for x, y in zip(bt, bt2)])
            mK = min(N, max(2, int(N * a.r1))); idx1 = np.sort(np.argsort(sc)[-mK:])
            cum, hr_short = shortlist_obs(ids, s, e, e_feats[torch.tensor(idx1, device=dev)], mK)
            obsS = pr(cum.sum(0)); conf = pr(cum.mean(0) / (cum.std(0) + 1e-8)); rp = pr(sc[idx1])
            # same two-stage machinery, but the shortlist comes from the no-RoPE-target prior
            idx1a = np.sort(np.argsort(scha)[-mK:])
            cuma, hr_shorta = shortlist_obs(ids, s, e, e_feats[torch.tensor(idx1a, device=dev)], mK)
            confa = pr(cuma.mean(0) / (cuma.std(0) + 1e-8)); rpa = pr(scha[idx1a])
            s12a_score = confa * pr(hr_shorta) + (1 - confa) * rpa
            idx1h = np.sort(np.argsort(schr)[-mK:])
            cumh, hr_shorth = shortlist_obs(ids, s, e, e_feats[torch.tensor(idx1h, device=dev)], mK)
            obsSh = pr(cumh.sum(0)); confh = pr(cumh.mean(0) / (cumh.std(0) + 1e-8)); rph = pr(schr[idx1h])
            s12h_score = confh * pr(hr_shorth) + (1 - confh) * rph
            def E(ix): return e_feats.index_select(0, torch.tensor(np.sort(ix), device=dev, dtype=torch.long))
            def poolE(K):
                grp = np.array_split(np.arange(N), K)
                return torch.stack([e_feats[gi].mean(0) for gi in grp if len(gi)]).to(e_feats.dtype)
            gold = it['gold']
            acc['full'].append(1.0 if pick(lgf, cids, letters) == gold else 0.0)
            rec = {'gold': gold, 'N': int(N), 'acc': {'full': acc['full'][-1]}}
            for k in keeps:
                K = max(1, int(N * k))
                sel = {'random': rng.choice(N, size=K, replace=False), 'vad': np.argsort(rms)[-K:],
                       's1': np.argsort(sc)[-K:], 'fastvN': np.argsort(obs2)[-K:],
                       'headrouter': np.argsort(hrN)[-K:],
                       'fastvS': idx1[np.argsort(obsS)[-K:]],
                       's12': idx1[np.argsort(conf * obsS + (1 - conf) * rp)[-K:]],
                       's12_hrprec': idx1[np.argsort(conf * pr(hr_short) + (1 - conf) * rp)[-K:]],
                       's1hr': np.argsort(schr)[-K:],
                       's1_strat': strat_topk(sc, K, a.strat_bins),
                       's1hr_strat': strat_topk(schr, K, a.strat_bins),
                       's12hr_prior': idx1h[np.argsort(s12h_score)[-K:]],
                       's12hr_prior_strat': idx1h[strat_topk(s12h_score, K, a.strat_bins)],
                       's1hrall': np.argsort(scha)[-K:],
                       's12hrall_prior': idx1a[np.argsort(s12a_score)[-K:]],
                       'headrouter_all': np.argsort(hraN)[-K:],
                       # target ablation: ceiling (select by the target itself) vs achieved (by its prior)
                       'gtop': np.argsort(g)[-K:],
                       'gdeeptop': np.argsort(gdp)[-K:],
                       's1early': np.argsort(SC['early'])[-K:],
                       's1deep': np.argsort(SC['deep'])[-K:]}
                for m, ix in sel.items():
                    if only is not None and m not in only: continue
                    ok = 1.0 if pick(score(ids, s, e, E(ix)), cids, letters) == gold else 0.0
                    acc['%s_%s' % (m, k)].append(ok); rec['acc']['%s_%s' % (m, k)] = ok
                if only is None or 'pool' in only:
                    ok = 1.0 if pick(score(ids, s, e, poolE(K)), cids, letters) == gold else 0.0
                    acc['pool_%s' % k].append(ok); rec['acc']['pool_%s' % k] = ok
            recs.append(rec)
            if len(recs) % 5 == 0:
                json.dump({'partial': True, 'n': len(recs), 'test_offset': a.test_offset,
                           'test_rho': float(np.mean(rhos)),
                           'acc': {kk: float(np.mean(v)) for kk, v in acc.items() if v}, 'recs': recs},
                          open(a.out.replace('.json', '_partial.json'), 'w'))
                print('  %d/%d N=%d rho~%.3f full=%.3f' % (len(recs), len(test), N, np.mean(rhos),
                                                           np.mean(acc['full'])), flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print('OOM', ti, flush=True)
        except Exception as ex:
            torch.cuda.empty_cache(); print('err', str(ex)[:110], flush=True)
    m = lambda v: float(np.mean(v)) if v else float('nan')
    out = {'model': 'voxtral-mini-3b', 'bench': a.bench + '_mcq', 'n': len(recs),
           'test_offset': a.test_offset, 'r1': a.r1, 'L': a.L, 'keeps': keeps,
           'selection_context': 'prompt_only', 'test_rho': m(rhos), 'test_rho_hr': m(rhos_hr), 'test_rho_hrall': m(rhos_ha),
           'rho_by_target': {t: m(RHO[t]) for t in TGT},
           'strat_bins': a.strat_bins,
           'acc': {k: m(v) for k, v in acc.items() if v}, 'recs': recs}
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, 'w'), indent=1)
    print('rho by target: ' + '  '.join('%s=%.3f' % (t, m(RHO[t])) for t in TGT) + '  | full=%.3f n=%d' % (m(acc['full']), len(recs)))
    for k in keeps:
        shown = [x for x in METH if acc['%s_%s' % (x, k)]]
        print('keep %.2f: ' % k + ' '.join('%s=%.3f' % (x, m(acc['%s_%s' % (x, k)])) for x in shown))
    print('saved', a.out)


if __name__ == '__main__':
    main()
