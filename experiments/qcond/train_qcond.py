"""Question-conditioned Stage-1 predictor, step 2 of 3: fit and score.

Fits on the items the release prior was fit on (MMSU 400, DREAM 400 and the 100 RACE questions;
extract_qcond.prior_fit_keys) and scores held-out items of the complete sets by per-clip
Spearman rho against one target, by default the question-dependent text-row target.

  release_prior  the frozen release prior, priors/qwen2_5_omni_3b.npy, as deployed
  ridge          the prior's recipe refit to this target: probe_learnability.ridge_fit (lam=10)
                 on the encoder output, per-clip z-scored target; saved as ridge_<target>.npy,
                 a drop-in --prior_npy for the MCQ harness
  qcond          ridge + (U q + c).(V z_i): q = frozen MiniLM embedding of the question text,
                 z_i = standardised encoder output of token i; U, V of rank r, trained with a
                 per-clip ranking loss from U = 0, i.e. from ridge exactly
  qcond_meanq    qcond with the mean training question for every item (question-blind control)
  qcond_swapq    qcond with the question of another item, on other audio (control)
References, not pre-LM predictors: audio_target (the release prior's own target on the same item)
and obs_L<L> (text-row attention over layers < L: what Stage 2 observes, after L layers on all N).
Intervals: 95% bootstrap over audio clips, so questions that share a clip are resampled together.

Run (after extract_qcond.py; README.md):  python train_qcond.py --text_model <MiniLM dir>
"""
from __future__ import annotations
import os, sys, re, json, glob, time, random, hashlib, argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')    # deterministic cuBLAS
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.torch_version import TorchVersion
torch.serialization.add_safe_globals([TorchVersion])   # extract_qcond.py stores torch.__version__ in each part's meta

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
REL = os.environ.get('AA_ROOT', REPO)
for _d in (os.path.join(REL, 'lib'), os.path.join(REL, 'analysis')):
    if _d not in sys.path:
        sys.path.append(_d)
from probe_learnability import ridge_fit, ridge_pred, spearman

PRIOR_SHA1 = 'cb521736b7cbadf8e89b9ac5c913d1eab56d4f19'      # priors/qwen2_5_omni_3b.npy
TEXT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
MAX_LEN = 256                                                 # MiniLM's sentence-transformers limit
PRED = ['release_prior', 'ridge', 'qcond', 'qcond_meanq', 'qcond_swapq']
DIFFS = [('qcond', 'ridge'), ('qcond', 'release_prior'), ('ridge', 'release_prior'),
         ('qcond', 'qcond_meanq'), ('qcond', 'qcond_swapq')]
PART = re.compile(r'part(\d{4})of(\d{4})\.pt$')


def zc(v):
    """Per-clip z-score, the one the release prior's fitter applies to its target
    (cross_type_universal_rb.py, encg); every target here gets the same."""
    v = np.asarray(v, np.float64)
    return (v - v.mean()) / (v.std() + 1e-6)


def rankz(v):
    return zc(np.argsort(np.argsort(v)).astype(np.float64))


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device(d):
    return ('cuda' if torch.cuda.is_available() else 'cpu') if d == 'auto' else d


def load_bench(data_dir, bench, allow_partial=False):
    """extract_qcond.py output of one benchmark -> (items, {aid: bf16 [N, D]}, failed, manifest)."""
    d = os.path.join(data_dir, bench)
    man = json.load(open(os.path.join(d, 'manifest.json')))
    P, got = man['n_parts'], {}
    for f in glob.glob(os.path.join(d, 'part*of*.pt')):
        mt = PART.search(os.path.basename(f))
        if mt and int(mt.group(2)) == P and os.path.exists(f[:-3] + '.feats.pt'):
            got[int(mt.group(1))] = f
    miss = sorted(set(range(P)) - set(got))
    if miss and not allow_partial:
        raise SystemExit(f'{bench}: {len(miss)} of {P} parts missing (first {miss[:8]}); finish '
                         f'extract_qcond.py --bench {bench}, or pass --allow_partial')
    items, feats, failed = [], {}, []
    for j in sorted(got):
        x = torch.load(got[j], map_location='cpu', weights_only=True)
        items += x['items']; failed += x['failed']
        feats.update(torch.load(got[j][:-3] + '.feats.pt', map_location='cpu', weights_only=True))
    if not miss and len(items) + len(failed) != man['n_items']:
        print(f'WARNING {bench}: {len(items)} items + {len(failed)} failed != {man["n_items"]} in the manifest', flush=True)
    print(f'[load] {bench}: {len(items)} items on {len(feats)} clips, {len(failed)} failed in extraction, '
          f'{len(miss)} parts missing', flush=True)
    return items, feats, failed, man


@torch.no_grad()
def embed_texts(texts, model_path, dev, bs=64):
    """all-MiniLM-L6-v2's sentence-transformers recipe (Transformer -> mean pooling -> L2 norm)
    with plain transformers, so sentence-transformers need not be installed."""
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_path)
    enc = AutoModel.from_pretrained(model_path).to(dev).eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt').to(dev)
        h = enc(**b).last_hidden_state.float()
        m = b['attention_mask'].unsqueeze(-1).float()
        out.append(F.normalize((h * m).sum(1) / m.sum(1).clamp_min(1e-9), dim=-1).cpu())
    return torch.cat(out)


def item_text(it, mode):
    return it['qtext'] if mode == 'full' else it['q']


def question_embeddings(items, text_model, mode, cache_dir, dev):
    """rb_key -> frozen question embedding [dq], cached in cache_dir per (model, text mode)."""
    tag = hashlib.sha1(f'{text_model}|{mode}|{MAX_LEN}'.encode()).hexdigest()[:10]
    fn = os.path.join(cache_dir, f'qemb_{tag}.pt')
    have = {}
    if os.path.exists(fn):
        c = torch.load(fn, map_location='cpu', weights_only=True)
        have = dict(zip(c['keys'], c['emb']))
    need = [it for it in items if it['rb_key'] not in have]
    if need:
        E = embed_texts([item_text(it, mode) for it in need], text_model, dev)
        have.update(zip([it['rb_key'] for it in need], E))
        keys = sorted(have)
        torch.save({'keys': keys, 'emb': torch.stack([have[k] for k in keys]),
                    'text_model': text_model, 'qtext': mode}, fn)
        print(f'[text] embedded {len(need)} texts with {text_model} -> {fn}', flush=True)
    return {it['rb_key']: have[it['rb_key']] for it in items}


def make_splits(items, a):
    """train = the release prior's fit items; eval = items on audio the training never saw (RACE,
    by default, also outside the prior's 100 reserved articles: the paper's 483-question pool)."""
    items = [it for it in items if it['N'] >= 3]
    race_more = lambda it: it['bench'] == 'race' and a.race_fit == 'articles' and it['rb_fit_article']
    tr = [it for it in items if it['in_prior_fit'] or race_more(it)]
    seen = {it['aid'] for it in tr}
    ev = [it for it in items if it['aid'] not in seen and not
          (it['bench'] == 'race' and a.race_eval == 'articles' and it['rb_fit_article'])]
    if a.extra_train_frac > 0:            # optional: move a share of held-out clips into training
        rng, mv = np.random.default_rng(a.seed), set()
        for b in sorted({it['bench'] for it in ev}):
            ids = sorted({it['aid'] for it in ev if it['bench'] == b})
            mv |= {ids[i] for i in rng.permutation(len(ids))[:int(round(a.extra_train_frac * len(ids)))]}
        tr += [it for it in ev if it['aid'] in mv]
        ev = [it for it in ev if it['aid'] not in mv]
    return tr, ev


def val_split(tr, frac, seed):
    """A validation share of the training clips, per benchmark, whole clips only."""
    rng, va = np.random.default_rng(seed), set()
    for b in sorted({it['bench'] for it in tr}):
        ids = sorted({it['aid'] for it in tr if it['bench'] == b})
        va |= {ids[i] for i in rng.permutation(len(ids))[:max(1, int(round(frac * len(ids))))]}
    return [it for it in tr if it['aid'] not in va], [it for it in tr if it['aid'] in va]


def fit_ridge(items, feats, tgt):
    """The release prior's recipe on these items: one row per audio token, y = z-scored target."""
    X = np.concatenate([feats[it['aid']].float().numpy() for it in items])
    y = np.concatenate([zc(it['targets'][tgt].numpy()) for it in items])
    return ridge_fit(X, y)


def feat_stats(items, feats):
    s = s2 = 0.0; n = 0
    for it in items:
        h = feats[it['aid']].double()
        s = s + h.sum(0); s2 = s2 + (h * h).sum(0); n += h.shape[0]
    mu = s / n
    return mu.float(), (s2 / n - mu * mu).clamp_min(1e-12).sqrt().float()


class QHead(nn.Module):
    """score_i = w.h_i + b + (U q + c).(V z_i), z_i = (h_i - mu) / sd.
    (w, b) is the ridge fit to the same target, frozen unless train_w; U and c start at zero, so
    the head starts as ridge and learns only the question interaction on top of it."""

    def __init__(self, w0, mu, sd, dq, r, train_w=False):
        super().__init__()
        D = mu.numel(); w0 = torch.as_tensor(w0, dtype=torch.float32)
        for nm, v in (('w', w0[:D]), ('b', w0[D:])):
            if train_w:
                setattr(self, nm, nn.Parameter(v.clone()))
            else:
                self.register_buffer(nm, v.clone())
        self.register_buffer('mu', mu.float().clone()); self.register_buffer('sd', sd.float().clone())
        self.U = nn.Linear(dq, r)
        nn.init.zeros_(self.U.weight); nn.init.zeros_(self.U.bias)
        self.V = nn.Linear(D, r, bias=False)

    def forward(self, h, q):                 # h [N, D] float32, q [dq] -> [N]
        Vs = self.V.weight / self.sd         # V on the standardised features, without an [N, D] copy
        return h @ self.w + self.b + (h @ Vs.T - Vs @ self.mu) @ self.U(q)


def clip_loss(s, t, kind):
    if kind == 'corr':                       # 1 - Pearson(s, rank-z target): a smooth Spearman
        s = s - s.mean()
        return 1 - (s @ t) / (s.norm() * t.norm() + 1e-8)
    return -(F.softmax(t, 0) * F.log_softmax(s, 0)).sum()     # ListNet on the z-scored target


@torch.no_grad()
def head_scores(m, h, q):
    m.eval()
    return m(h, q).cpu().numpy()


def run_head(tr, va, H, Q, tgt, a, r, epochs, w0, mu, sd, dev):
    """Train one head from the ridge init. With va, keep the best epoch by mean validation rho;
    epoch 0 is ridge itself, so a head that never beats it stays ridge."""
    seed_all(a.seed)
    dq = next(iter(Q.values())).numel()
    m = QHead(w0, mu, sd, dq, r, a.train_w).to(dev)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    f = rankz if a.loss == 'corr' else zc
    tt = {it['rb_key']: torch.as_tensor(f(it['targets'][tgt].numpy()), dtype=torch.float32, device=dev)
          for it in tr}
    val = lambda: float(np.mean([spearman(head_scores(m, H[it['aid']], Q[it['rb_key']]),
                                          it['targets'][tgt].numpy()) for it in va]))
    snap = lambda: {k: v.detach().clone() for k, v in m.state_dict().items()}
    rng = np.random.default_rng(a.seed)
    curve = [val()] if va else []
    best, best_ep, best_state, bad = (curve[0] if va else -np.inf), 0, snap(), 0
    for ep in range(1, epochs + 1):
        m.train()
        order = rng.permutation(len(tr))
        for i in range(0, len(order), a.batch):
            bt = [tr[j] for j in order[i:i + a.batch]]
            loss = sum(clip_loss(m(H[it['aid']], Q[it['rb_key']]), tt[it['rb_key']], a.loss)
                       for it in bt) / len(bt)
            opt.zero_grad(); loss.backward(); opt.step()
        if va:
            curve.append(val())
            if curve[-1] > best + 1e-4:
                best, best_ep, best_state, bad = curve[-1], ep, snap(), 0
            else:
                bad += 1
                if bad >= a.patience:
                    break
    if va:
        m.load_state_dict(best_state)
    return m, best_ep, best, curve


def swap_map(ev, seed):
    """Each held-out item -> another item of its benchmark on different audio (seeded)."""
    rng, out = np.random.default_rng(seed), {}
    for b in sorted({it['bench'] for it in ev}):
        xs = [it for it in ev if it['bench'] == b]
        order = rng.permutation(len(xs))
        for p, i in enumerate(order):
            for d in range(1, len(xs)):
                j = order[(p + d) % len(xs)]
                if xs[j]['aid'] != xs[i]['aid']:
                    out[xs[i]['rb_key']] = xs[j]['rb_key']
                    break
    return out


def boot(vals, groups, B, seed, chunk=500):
    """Mean with a 95% percentile interval, resampling audio clips. The same seed and clip set give
    the same draws for every predictor of a benchmark, so differences are paired."""
    v = np.asarray(vals, np.float64)
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    G = int(g.max()) + 1
    S, C = np.bincount(g, v, G), np.bincount(g, minlength=G).astype(np.float64)
    rng, ms = np.random.default_rng(seed), []
    for i in range(0, B, chunk):
        idx = rng.integers(0, G, (min(chunk, B - i), G))
        ms.append(S[idx].sum(1) / C[idx].sum(1))
    ms = np.concatenate(ms)
    return {'mean': float(v.mean()), 'lo': float(np.percentile(ms, 2.5)),
            'hi': float(np.percentile(ms, 97.5)), 'n': int(len(v)), 'n_audio': G}


@torch.no_grad()
def evaluate(ev, feats, Q, qbar, swap, w_rel, w_r, head, tgt, L, dev):
    by = {}
    for it in ev:
        by.setdefault(it['aid'], []).append(it)
    rows = []
    for aid, xs in by.items():
        hn = feats[aid].float().numpy(); hd = torch.from_numpy(hn).to(dev)
        rel, rid, mq = ridge_pred(w_rel, hn), ridge_pred(w_r, hn), head_scores(head, hd, qbar)
        for it in xs:
            y = it['targets'][tgt].numpy()
            P = {'release_prior': rel, 'ridge': rid, 'qcond': head_scores(head, hd, Q[it['rb_key']]),
                 'qcond_meanq': mq,
                 'qcond_swapq': head_scores(head, hd, Q[swap.get(it['rb_key'], it['rb_key'])])}
            for nm, k in (('audio_target', 'audio'), (f'obs_L{L}', f'text_L{L}')):
                if k != tgt:
                    P[nm] = it['targets'][k].numpy()
            row = {'rb_key': it['rb_key'], 'bench': it['bench'], 'aid': aid, 'N': it['N']}
            row.update({nm: spearman(v, y) for nm, v in P.items()})
            row['release_prior_on_audio'] = spearman(rel, it['targets']['audio'].numpy())
            rows.append(row)
    return rows


@torch.no_grad()
def question_dependence(ev, feats, Q, head, tgt, dev, B, seed):
    """Clips with >= 2 held-out questions: how much the target moves with the question, and
    whether the head follows the question on the same audio (own vs a sibling's question)."""
    by = {}
    for it in ev:
        by.setdefault(it['aid'], []).append(it)
    multi = {k: v for k, v in by.items() if len(v) >= 2}
    if not multi:
        return None
    pt, pa, own, sib, grp = [], [], [], [], []
    for aid, xs in multi.items():
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                pt.append(spearman(xs[i]['targets'][tgt].numpy(), xs[j]['targets'][tgt].numpy()))
                pa.append(spearman(xs[i]['targets']['audio'].numpy(), xs[j]['targets']['audio'].numpy()))
        hd = feats[aid].float().to(dev)
        for i, it in enumerate(xs):
            y = it['targets'][tgt].numpy()
            own.append(spearman(head_scores(head, hd, Q[it['rb_key']]), y))
            sib.append(spearman(head_scores(head, hd, Q[xs[(i + 1) % len(xs)]['rb_key']]), y))
            grp.append(aid)
    return {'n_audio': len(multi), 'n_pairs': len(pt),
            'target_rho_between_questions': float(np.mean(pt)),
            'audio_target_rho_between_questions': float(np.mean(pa)),      # causal: should be ~1
            'qcond_own_question': boot(own, grp, B, seed),
            'qcond_sibling_question': boot(sib, grp, B, seed),
            'own_minus_sibling': boot(np.subtract(own, sib), grp, B, seed)}


def summarize(rows, qdep, B, seed):
    out = {}
    for b in sorted({r['bench'] for r in rows}):
        rs = [r for r in rows if r['bench'] == b]
        g = [r['aid'] for r in rs]
        names = [k for k in rs[0] if k not in ('rb_key', 'bench', 'aid', 'N', 'release_prior_on_audio')]
        out[b] = {'predictors': {nm: boot([r[nm] for r in rs], g, B, seed) for nm in names},
                  'diffs': {f'{x} - {y}': boot([r[x] - r[y] for r in rs], g, B, seed) for x, y in DIFFS},
                  'sanity': {'release_prior_vs_audio_target': boot([r['release_prior_on_audio'] for r in rs], g, B, seed)},
                  'question_dependence': qdep.get(b)}
    return out


def show(summ):
    f = lambda c, sg='': f"{c['mean']:{sg}.3f} [{c['lo']:{sg}.3f},{c['hi']:{sg}.3f}]"
    for b, r in summ.items():
        p = r['predictors']; n0 = next(iter(p.values()))
        print(f"\n== {b}: {n0['n']} held-out items on {n0['n_audio']} clips; per-clip Spearman rho, 95% CI")
        for nm, c in p.items():
            print(f'  {nm:15s} {f(c)}' + ('   (reference, not a pre-LM predictor)' if nm not in PRED else ''))
        for nm, c in r['diffs'].items():
            print(f'  {nm:28s} {f(c, "+")}')
        s = r['sanity']['release_prior_vs_audio_target']
        print(f'  sanity: release prior vs its own (audio-row) target {f(s)}')
        q = r['question_dependence']
        if q:
            print(f"  same clip, different question ({q['n_audio']} clips, {q['n_pairs']} pairs): target rho "
                  f"{q['target_rho_between_questions']:.3f} (audio target {q['audio_target_rho_between_questions']:.3f}); "
                  f"qcond own {q['qcond_own_question']['mean']:.3f} vs sibling's question "
                  f"{q['qcond_sibling_question']['mean']:.3f}, diff {f(q['own_minus_sibling'], '+')}")


def main():
    RD = os.environ.get('RESULTS_DIR', './audio_attn/results')
    ap = argparse.ArgumentParser(description='Fit and score the audio-only and question-conditioned predictors.')
    ap.add_argument('--data_dir', default=os.path.join(RD, 'qcond'), help='extract_qcond.py --out_dir')
    ap.add_argument('--out_dir', default='', help='default: --data_dir')
    ap.add_argument('--benches', default='mmsu,dream,race')
    ap.add_argument('--target', default='text', help='text (default), text_rn, last8, last1, text_L2, audio')
    ap.add_argument('--prior_npy', default=os.path.join(REL, 'priors', 'qwen2_5_omni_3b.npy'))
    ap.add_argument('--text_model', default=os.environ.get('QCOND_TEXT_MODEL', TEXT_MODEL),
                    help='HF id (resolved offline from HF_HOME) or a local snapshot directory')
    ap.add_argument('--qtext', default='full', choices=['full', 'q'],
                    help='full = question + options + instruction, the text after the audio; q = question only')
    ap.add_argument('--rank', default='16,32,64', help='candidate ranks; picked on the validation clips')
    ap.add_argument('--loss', default='corr', choices=['corr', 'listnet'])
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--batch', type=int, default=16, help='clips per step')
    ap.add_argument('--val_frac', type=float, default=0.15)
    ap.add_argument('--train_w', action='store_true', help='also train the ridge part of the head')
    ap.add_argument('--race_fit', default='prior', choices=['prior', 'articles'],
                    help="prior = the release prior's 100 RACE questions; articles = every question on its 100 articles")
    ap.add_argument('--race_eval', default='articles', choices=['articles', 'audio'],
                    help='articles = outside the 100 reserved articles (483); audio = any clip the training never saw')
    ap.add_argument('--extra_train_frac', type=float, default=0.0,
                    help='also train ridge and head on this share of the held-out clips (default 0)')
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--allow_partial', action='store_true', help='score whatever parts exist (smoke runs)')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    dev = pick_device(a.device); out_dir = a.out_dir or a.data_dir
    os.makedirs(out_dir, exist_ok=True)
    seed_all(a.seed); t0 = time.time()

    items, feats, failed, mans = [], {}, {}, {}
    for b in a.benches.split(','):
        it_b, f_b, failed[b], mans[b] = load_bench(a.data_dir, b, a.allow_partial)
        items += it_b; feats.update(f_b)
    Ls = {m['L'] for m in mans.values()}
    if len(Ls) != 1:
        raise SystemExit(f'benchmarks were extracted with different --L: {Ls}')
    L, tgt = Ls.pop(), a.target
    if tgt not in items[0]['targets']:
        raise SystemExit(f'--target {tgt}: the extraction has {sorted(items[0]["targets"])}')
    fk = {b: set(m['fit_keys']) for b, m in mans.items()}
    lost = {b: sum(1 for x in failed[b] if x['rb_key'] in fk[b]) for b in mans}
    if any(lost.values()):
        print(f'WARNING: fit items lost in extraction {lost}: training is smaller than the prior\'s fit set', flush=True)

    w_np = np.load(a.prior_npy)
    sha = hashlib.sha1(open(a.prior_npy, 'rb').read()).hexdigest()
    if sha != PRIOR_SHA1:
        print(f'WARNING: {a.prior_npy} sha1 {sha[:8]} is not the release 3B prior ({PRIOR_SHA1[:8]})', flush=True)
    D = next(iter(feats.values())).shape[1]
    if w_np.shape != (D + 1,):
        raise SystemExit(f'{a.prior_npy}: shape {w_np.shape}, features need ({D + 1},)')
    w_rel = torch.as_tensor(w_np, dtype=torch.float32)        # ridge_pred multiplies by a torch w

    tr, ev = make_splits(items, a)
    tr0, va = val_split(tr, a.val_frac, a.seed)
    cnt = lambda xs: {b: [sum(1 for x in xs if x['bench'] == b), len({x['aid'] for x in xs if x['bench'] == b})]
                      for b in mans}
    split = {'train': cnt(tr), 'val': cnt(va), 'eval': cnt(ev), 'note': '[items, clips] per benchmark'}
    print(f'[split] train {split["train"]}  val (inside train) {split["val"]}  eval {split["eval"]}', flush=True)

    Q = question_embeddings(items, a.text_model, a.qtext, a.data_dir, dev)
    Qd = {k: v.to(dev) for k, v in Q.items()}
    H = {aid: feats[aid].to(dev, torch.float32) for aid in {it['aid'] for it in tr}}

    # 1) choose rank and epoch count on the validation clips, from a ridge fit without them
    w0, mu0, sd0 = fit_ridge(tr0, feats, tgt), *feat_stats(tr0, feats)
    sel = []
    for r in [int(x) for x in a.rank.split(',')]:
        _, ep, rho, curve = run_head(tr0, va, H, Qd, tgt, a, r, a.epochs, w0, mu0, sd0, dev)
        sel.append({'rank': r, 'best_epoch': ep, 'val_rho': rho, 'val_rho_ridge': curve[0], 'val_curve': curve})
        print(f'[select] rank {r}: val rho {rho:.4f} at epoch {ep} (ridge {curve[0]:.4f})', flush=True)
    best = max(sel, key=lambda x: (x['val_rho'], -x['rank']))
    if best['best_epoch'] == 0:
        print('[select] no epoch beat ridge on validation: the final head equals ridge', flush=True)
    # 2) refit on all training clips with the chosen rank and epoch count
    w_r = fit_ridge(tr, feats, tgt)
    mu, sd = feat_stats(tr, feats)
    head, *_ = run_head(tr, [], H, Qd, tgt, a, best['rank'], best['best_epoch'], w_r, mu, sd, dev)
    qbar = torch.stack([Q[it['rb_key']] for it in tr]).mean(0).to(dev)

    tag = f'{tgt}{a.tag}'
    np.save(os.path.join(out_dir, f'ridge_{tag}.npy'), w_r.numpy().astype(np.float32))
    ck = os.path.join(out_dir, f'qcond_head_{tag}.pt')
    torch.save({'state': {k: v.cpu() for k, v in head.state_dict().items()}, 'rank': best['rank'],
                'train_w': a.train_w, 'D': D, 'dq': int(qbar.numel()), 'target': tgt, 'L': L,
                'text_model': a.text_model, 'qtext': a.qtext, 'max_len': MAX_LEN,
                'qbar': qbar.cpu(), 'ridge': w_r.float(), 'train_keys': [it['rb_key'] for it in tr],
                'benches': a.benches, 'data_dir': os.path.abspath(a.data_dir)}, ck)

    # 3) score the held-out items
    rows = evaluate(ev, feats, Qd, qbar, swap_map(ev, a.seed), w_rel, w_r, head, tgt, L, dev)
    qdep = {b: question_dependence([x for x in ev if x['bench'] == b], feats, Qd, head, tgt, dev, a.n_boot, a.seed)
            for b in mans}
    summ = summarize(rows, qdep, a.n_boot, a.seed)
    n_par = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f'\ntarget = {tgt}, L = {L}, head rank {best["rank"]} ({n_par} trained parameters, '
          f'{best["best_epoch"]} epochs), text = {a.qtext} via {a.text_model}', flush=True)
    show(summ)
    res = {'config': vars(a), 'device': dev, 'L': L, 'prior_sha1': sha, 'split': split,
           'extraction_failed': {b: len(v) for b, v in failed.items()}, 'fit_items_lost': lost,
           'selection': sel, 'chosen': {k: best[k] for k in ('rank', 'best_epoch', 'val_rho', 'val_rho_ridge')},
           'head_trained_params': n_par, 'results': summ, 'per_item': rows,
           'files': {'head': ck, 'ridge_npy': os.path.join(out_dir, f'ridge_{tag}.npy')},
           'minutes': (time.time() - t0) / 60}
    fn = os.path.join(out_dir, f'qcond_results_{tag}.json')
    json.dump(res, open(fn, 'w'), indent=1)
    print(f'\nsaved {fn}\n      {ck}\n      {res["files"]["ridge_npy"]}  ({res["minutes"]:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
