#!/usr/bin/env python3
"""LongNat-ext collector (PREREG Addendum 3): code/longnat_table.py with the ext paths and ready flag only
(default root results/longnat_ext, data data/longnat_ext, flag EXT_READY instead of FULL_READY; labels).
LongNat collector: accuracy and end-to-end latency on the same natural 20-60 min recordings, in one
table. PREREG.md (sections 4-8, plus its dated addenda) defines every number written here.

  python longaudio/natural/longnat_table_ext.py --root $RESULTS_DIR/longnat_ext --data_root $AA_DATA_ROOT/longnat_ext
  (CPU only; any python 3.9+ with numpy)

Reads   <data>/manifest.json (+ EXT_READY), <root>/{Q30,T30,T3}_SUBSET
        <root>/<arch>/acc_<tag>/stories/*.jsonl   accuracy (30B: tags main + arms; 3B: main)
        <root>/<arch>/time_<tag>/stories/*.jsonl  latency (tag main)
        <root>/<arch>/<run dir>/meta_*.json       provenance of every tabled run
Writes  <out>/TABLE.md, <out>/table.json          (out defaults to root)

Only records whose story fingerprint (audio sha256 + path + duration + full question list) equals the
current manifest's enter the table; stale files the harness moved aside (*.stale_*) are never read.
"""
from __future__ import annotations
import os, sys, json, glob, argparse, hashlib, math, datetime
from collections import defaultdict, Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

ARCHS = ['qwen3', 'qwen2_5']
MODEL = {'qwen2_5': 'Qwen2.5-Omni-3B', 'qwen3': 'Qwen3-Omni-30B-A3B-Instruct'}
RATIOS = {'qwen2_5': {'cons': (0.85, 0.65), 'aggr': (0.50, 0.35)},
          'qwen3': {'cons': (0.85, 0.55), 'aggr': (0.65, 0.35)}}
PRIOR_SHA1 = {'qwen2_5': 'cb521736b7cbadf8e89b9ac5c913d1eab56d4f19',
              'qwen3': '9585f0e8d2722c90ac872fe6c95ef1945beb46f6'}
ACC_TAGS = {'qwen3': ['main', 'arms'], 'qwen2_5': ['main']}
PRE = ['pool', 'vad', 'random', 'dart', 's1', 's1cov']
S2 = ['s2prec', 's2obs', 's2prior']
BASELINES = PRE + ['fastv']                 # PREREG section 6, comparison 3
BINS = ['20-30', '30-45', '45-60']
REFS = {'qwen3': ['full'], 'qwen2_5': ['trunc', 'vote']}
NI_MARGIN = 0.03                            # PREREG section 6, comparison 1
COVERAGE_FLOOR = 0.5                        # PREREG addendum 1 (headline-baseline eligibility)
NAMES = {'noaudio': 'no audio', 'full': 'full audio', 'trunc': 'truncated full (first MAXPOS-P tokens)',
         'vote': '1-min chunk vote (most confident window)', 'fastv': 'FastV (text rows, L=2, cut + replay)',
         'fastv8': 'FastV, deployed parity (last 8 rows, fresh forward)', 'pool': 'uniform pooling',
         'vad': 'VAD (RMS energy top-K)', 'random': 'random (mean of 2 draws)', 'dart': 'DART',
         's1': 'Stage 1 only (prior top-K)', 's1cov': 'Stage 1, time-stratified (s1:cov)',
         's2prec': '**Triage (deployed: prior shortlist + L=2 PREC)**',
         's2obs': 'Triage shortlist, attention only', 's2prior': 'Triage shortlist, prior only'}

# The paper's own A100 end-to-end accounting, quoted in substance from its efficiency appendix as it stood on
# 2026-09-23 (later versions changed these figures). Its operating points are that appendix's efficiency
# points (3B MCQ .50/.20, 30B MCQ .85/.35), NOT this run's points.
PAPER_A100 = [
    ('3B', 'A100: encoder 811 ms at 5 min and 3.26 s at 20 min, 2.6x and 1.9x its full-audio LM prefill, so LM-prefill '
           'speedups of 4.5x and 6.3x become 1.28x and 1.41x end to end (MCQ aggressive point .50/.20)'),
    ('3B', 'A100, transcription budgets: 1.11x at .85/.65 and 1.16x at .80/.50 on 5 min, 1.25x at .80/.50 on 20 min, end to end'),
    ('30B', 'A100: encoder 28 ms at 1 min and 1.44 s at 40 min, 1%-21% of its LM prefill; "There 1.70x becomes 1.51x, the '
            'largest end-to-end speedup we measure"'),
    ('30B', 'GH200, Tab. eff (40 min, MCQ aggressive .85/.35): LM prefill 3.4-3.6 s -> 2.2-2.9 s (1.6x); a measured ~2.0 s of '
            'prefill is weight-bound and does not fall with the token count'),
]


# ----------------------------------------------------------------------------- shared with the harness
def q_subset(qs, rule):
    if rule == 'all':
        return qs
    if rule == 'even':
        return qs[0::2]
    if rule == 'time2':
        return [qs[i] for i in (0, 2) if i < len(qs)]
    if rule == 'time1':
        return qs[:1]
    raise ValueError(rule)


def dur_bin(d):
    return '20-30' if d < 1800 else ('30-45' if d < 2700 else '45-60')


def story_fp(st):
    qs = [(q['qid'], q['question'], list(q['options']), int(q['answer_idx']), bool(q.get('hard', False)))
          for q in st['questions']]
    return hashlib.sha1(json.dumps([st.get('sha256'), st.get('audio_path'), st.get('duration_s'), qs],
                                   sort_keys=True).encode()).hexdigest()[:16]


def load_manifest(root):
    m = json.load(open(os.path.join(root, 'manifest.json')))
    if isinstance(m, dict) and 'stories' in m:
        st, info = m['stories'], {k: v for k, v in m.items() if k != 'stories'}
    elif isinstance(m, list):
        st, info = m, {}
    else:
        st, info = list(m.values()), {}
    if isinstance(st, dict):
        st = list(st.values())
    for s in st:
        s['story_id'] = str(s.get('story_id', s.get('article_id')))
        s['questions'] = sorted(s['questions'], key=lambda q: q['qid'])
    return sorted(st, key=lambda s: s['story_id']), info


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_jsonl(p):
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass                         # a line cut short by a crash
    return out


def key(a, p):
    return a if p is None else f'{a}@{p}'


def acc_rows():
    rows = [('noaudio', None), ('full', None), ('trunc', None), ('vote', None)]
    for p in ('cons', 'aggr'):
        rows += [(a, p) for a in ['fastv', 'fastv8'] + PRE + S2]
    return rows


# ----------------------------------------------------------------------------- statistics
def boot_delta(pairs, B, seed):
    """pairs: list of (story, arm_correct, ref_correct). Story-clustered paired bootstrap of the
    question-weighted mean difference; 95% percentile interval (PREREG section 6)."""
    if not pairs:
        return None
    by = defaultdict(lambda: [0.0, 0])
    for s, a, r in pairs:
        by[s][0] += a - r
        by[s][1] += 1
    S = sorted(by)
    d = np.array([by[s][0] for s in S], dtype=np.float64)
    n = np.array([by[s][1] for s in S], dtype=np.float64)
    delta = float(d.sum() / n.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(S), size=(B, len(S)))
    bs = d[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {'delta': delta, 'lo': float(lo), 'hi': float(hi), 'n_stories': len(S), 'n_q': int(n.sum())}


def mcnemar(pairs):
    """Discordant counts (b: arm right & ref wrong, c: the reverse) and the exact two-sided binomial p.
    Only for binary outcomes; descriptive (not clustered)."""
    if any((a not in (0.0, 1.0)) or (r not in (0.0, 1.0)) for _, a, r in pairs):
        return None
    b = sum(1 for _, a, r in pairs if a == 1.0 and r == 0.0)
    c = sum(1 for _, a, r in pairs if a == 0.0 and r == 1.0)
    m = b + c
    if m == 0:
        return {'b': 0, 'c': 0, 'p': 1.0}
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)
    return {'b': b, 'c': c, 'p': float(p)}


def median(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None


# ----------------------------------------------------------------------------- loading
def outcome(arms, a):
    """(status, correct, record) for arm key a; trunc 'same_as_full' resolves to full's result."""
    v = arms.get(a)
    if v is None:
        return 'missing', None, None
    st = v.get('status')
    if st == 'same_as_full':
        f = arms.get('full')
        if f is None:
            return 'missing', None, None
        if f.get('status') == 'ok':
            return 'ok', float(f['correct']), f
        return f.get('status', '?'), None, None
    if st == 'ok':
        return 'ok', float(v['correct']), v
    return st or '?', None, None


def load_acc(root, arch, tags, man_fp):
    qd, smeta, notes = {}, {}, Counter()
    for tag in tags:
        for p in sorted(glob.glob(os.path.join(root, arch, f'acc_{tag}', 'stories', '*.jsonl'))):
            sid = os.path.basename(p)[:-len('.jsonl')]
            recs = read_jsonl(p)
            fps = {r.get('fp') for r in recs if r.get('type') == 'story'}
            if sid not in man_fp:
                notes[f'acc_{tag}: story not in the manifest, excluded'] += 1
                continue
            if fps != {man_fp[sid]}:
                notes[f'acc_{tag}: story fingerprint differs from the manifest, excluded'] += 1
                continue
            for r in recs:
                if r.get('type') == 'story':
                    if tag == tags[0] or sid not in smeta:
                        smeta[sid] = r
                elif r.get('type') == 'q':
                    d = qd.setdefault((sid, r['qid']), {
                        'arms': {}, 'hard': bool(r['hard']), 'bin': r['bin'], 'duration_s': r['duration_s'],
                        'N': r['N'], 'P': r['P'], 'P_max': r['P_max'], 'answer_idx': r['answer_idx'],
                        'oom': [], 'err': []})
                    d['oom'] += r.get('oom', [])
                    d['err'] += r.get('err', [])
                    for a, v in r['arms'].items():
                        if a in d['arms'] and d['arms'][a].get('status') == 'ok':
                            notes['duplicate arm result (first kept)'] += 1
                            continue
                        d['arms'][a] = v
    return qd, smeta, notes


def load_time(root, arch, tag, man_fp, want):
    td, notes = {}, Counter()
    for p in sorted(glob.glob(os.path.join(root, arch, f'time_{tag}', 'stories', '*.jsonl'))):
        sid = os.path.basename(p)[:-len('.jsonl')]
        recs = read_jsonl(p)
        fps = {r.get('fp') for r in recs if r.get('type') == 'story'}
        if sid not in man_fp or fps != {man_fp[sid]}:
            notes['time: story not in the manifest or fingerprint changed, excluded'] += 1
            continue
        for r in recs:
            if r.get('type') != 'tq':
                continue
            if (sid, r['qid']) not in want:
                notes['time: question outside the timing subset (kept on disk, not tabled)'] += 1
                continue
            k = (sid, r['qid'], r['arm'])
            if k in td and td[k].get('status') == 'ok':
                notes['time: duplicate record (first kept)'] += 1
                continue
            td[k] = r
    return td, notes


def time_outcome(td, sid, qid, a):
    v = td.get((sid, qid, a))
    if v is None:
        return 'missing', None
    if v.get('status') == 'same_as_full':
        f = td.get((sid, qid, 'full'))
        return (f.get('status'), f) if f else ('missing', None)
    return v.get('status', '?'), v


def metas(root, arch):
    out = []
    dirs = [f'acc_{t}' for t in ACC_TAGS[arch]] + ['time_main']
    for p in sorted(x for d in dirs for x in glob.glob(os.path.join(root, arch, d, 'meta_*.json'))):
        try:
            m = json.load(open(p))
        except Exception:
            continue
        out.append({'path': os.path.relpath(p, root), 'script_md5': m.get('script_md5'),
                    'prior_sha1': m.get('prior_sha1'), 'manifest_sha256': m.get('manifest_sha256'),
                    'mode': m.get('mode'), 'tag': (m.get('args') or {}).get('tag'),
                    'q_subset': m.get('q_subset'), 'started': m.get('started'), 'finished': m.get('finished'),
                    'n_oom': m.get('n_oom'), 'n_err': m.get('n_err'),
                    'deployed': {k: v.get('md5') for k, v in (m.get('deployed_modules') or {}).items()},
                    'gpu': m.get('gpu'), 'torch': m.get('torch'), 'transformers': m.get('transformers')})
    return out


# ----------------------------------------------------------------------------- per-model analysis
def analyse(arch, root, stories, man_fp, a, B):
    by_sid = {s['story_id']: s for s in stories}
    rule_acc = 'all'
    if arch == 'qwen3':
        rule_acc = (open(os.path.join(root, 'Q30_SUBSET')).read().strip()
                    if os.path.exists(os.path.join(root, 'Q30_SUBSET')) else 'all')
    tfile = 'T30_SUBSET' if arch == 'qwen3' else 'T3_SUBSET'
    rule_time = (open(os.path.join(root, tfile)).read().strip()
                 if os.path.exists(os.path.join(root, tfile)) else 'time2')
    want = [(s['story_id'], q['qid']) for s in stories for q in q_subset(s['questions'], rule_acc)]
    qinfo = {(s['story_id'], q['qid']): q for s in stories for q in s['questions']}
    qd, smeta, notes = load_acc(root, arch, ACC_TAGS[arch], man_fp)
    extra_q = len([k for k in qd if k not in set(want)])
    if extra_q:
        notes[f'accuracy records outside the {rule_acc} subset (kept on disk, not tabled)'] += extra_q
    res = {'arch': arch, 'model': MODEL[arch], 'q_rule': rule_acc, 't_rule': rule_time,
           'n_stories_manifest': len(stories), 'n_q_subset': len(want), 'cells': {}, 'cmp': {}, 'bins': {},
           'lat': {}, 'speedup': {}, 'notes': dict(notes)}

    def arms_of(k):
        return qd.get(k, {'arms': {}})['arms']

    # ---- cells
    for (arm, p) in acc_rows():
        kk = key(arm, p)
        stat = Counter()
        ok = []
        toks, tokp = [], []
        for k in want:
            st, c, rec = outcome(arms_of(k), kk)
            stat[st] += 1
            if st == 'ok':
                ok.append((k, c))
                toks.append(rec.get('tok'))
                tokp.append(rec.get('tok_prefix'))
        same = sum(1 for k in want if arms_of(k).get(kk, {}).get('status') == 'same_as_full')
        cell = {'arm': arm, 'point': p, 'status': dict(stat), 'same_as_full': same,
                'n_q': len(ok), 'n_stories': len({k[0] for k, _ in ok})}
        if ok:
            cell['acc'] = float(np.mean([c for _, c in ok]))
            h = [c for k, c in ok if bool(qinfo[k].get('hard', False))]
            cell['acc_hard'] = float(np.mean(h)) if h else None
            cell['n_hard'] = len(h)
            cell['tok'] = median(toks)
            cell['tok_prefix'] = median(tokp)
            cell['bins'] = {}
            for b in BINS:
                v = [c for k, c in ok if dur_bin(by_sid[k[0]]['duration_s']) == b]
                cell['bins'][b] = {'acc': float(np.mean(v)) if v else None, 'n_q': len(v),
                                   'n_stories': len({k[0] for k, _ in ok if dur_bin(by_sid[k[0]]['duration_s']) == b})}
        res['cells'][kk] = cell

    def pairs(kk, rk, keys=None):
        out = []
        for k in (keys if keys is not None else want):
            s1, c1, _ = outcome(arms_of(k), kk)
            s2, c2, _ = outcome(arms_of(k), rk)
            if s1 == 'ok' and s2 == 'ok':
                out.append((k[0], c1, c2))
        return out

    def compare(kk, rk, keys=None):
        pr = pairs(kk, rk, keys)
        d = boot_delta(pr, B, a.seed)
        if d is None:
            return None
        d['mcnemar'] = mcnemar(pr)
        return d

    # ---- every arm against each reference (and the 3B's full where it fits: descriptive)
    refs = REFS[arch] + (['full'] if arch == 'qwen2_5' else [])
    for (arm, p) in acc_rows():
        kk = key(arm, p)
        for rk in refs:
            if kk == rk:
                continue
            c = compare(kk, rk)
            if c:
                res['cmp'][f'{kk}|{rk}'] = c
    # ---- per bin, against the primary reference (descriptive)
    rk0 = REFS[arch][0]
    for (arm, p) in acc_rows():
        kk = key(arm, p)
        if kk == rk0:
            continue
        for b in BINS:
            keys = [k for k in want if dur_bin(by_sid[k[0]]['duration_s']) == b]
            c = compare(kk, rk0, keys)
            if c:
                res['bins'][f'{kk}|{rk0}|{b}'] = c
    # ---- primary comparisons
    prim = []
    for p in ('cons', 'aggr'):
        ours = key('s2prec', p)
        for rk in REFS[arch]:
            c = res['cmp'].get(f'{ours}|{rk}')
            e = {'kind': 'reference', 'point': p, 'arm': ours, 'ref': rk, 'cmp': c}
            if arch == 'qwen3' and rk == 'full' and c:
                e['near_lossless'] = bool(c['lo'] >= -NI_MARGIN)
            prim.append(e)
        n_ours = res['cells'][ours]['n_q']
        cands = []
        for b in BASELINES:
            bk = key(b, p)
            c = compare(ours, bk)
            e = {'kind': 'baseline', 'point': p, 'arm': ours, 'ref': bk, 'cmp': c}
            if c:
                pr = pairs(ours, bk)
                e['ref_acc_paired'] = float(np.mean([r for _, _, r in pr]))
                e['ours_acc_paired'] = float(np.mean([o for _, o, _ in pr]))
                e['coverage'] = len(pr) / max(1, n_ours)
                if e['coverage'] >= COVERAGE_FLOOR:
                    cands.append(e)
            prim.append(e)
        if cands:
            # PREREG addendum 1: highest accuracy on the paired set; ties go to the baseline against
            # which s2prec's CI lower bound is lowest (the most conservative for us), then by name
            best = sorted(cands, key=lambda e: (-e['ref_acc_paired'], e['cmp']['lo'], e['ref']))[0]
            prim.append({'kind': 'strongest_baseline', 'point': p, 'arm': ours, 'ref': best['ref'],
                         'cmp': best['cmp'], 'ref_acc_paired': best['ref_acc_paired'],
                         'ours_acc_paired': best['ours_acc_paired'], 'coverage': best['coverage']})
    res['primary'] = prim

    # ---- budgets, clamps
    bud = {'n_stories': len(smeta), 'full_ok': 0, 'trunc_equals_full': 0, 'points': {}}
    for sid, sm in smeta.items():
        B_ = sm.get('budget', {})
        bud['full_ok'] += int(bool(B_.get('full_ok')))
        bud['trunc_equals_full'] += int(B_.get('M_trunc', 0) >= B_.get('N', 1))
        for p, v in (B_.get('points') or {}).items():
            d = bud['points'].setdefault(p, {'feasible': 0, 'infeasible_K': 0, 'clamped': 0, 'm_eff': []})
            if v.get('feasible'):
                d['feasible'] += 1
                d['clamped'] += int(bool(v.get('clamped')))
                d['m_eff'].append(v.get('m_eff'))
            else:
                d['infeasible_K'] += 1
    for p, d in bud['points'].items():
        m = [x for x in d.pop('m_eff') if x is not None]
        d['m_eff_min'] = min(m) if m else None
        d['m_eff_median'] = median(m)
    tpm = [sm.get('tok_per_min') for sm in smeta.values() if sm.get('tok_per_min')]
    bud['tok_per_min_median'] = median(tpm)
    res['budget'] = bud

    # ---- latency
    twant = {(s['story_id'], q['qid']) for s in stories for q in q_subset(s['questions'], rule_time)}
    td, tnotes = load_time(root, arch, 'main', man_fp, twant)
    res['notes'].update({k: v for k, v in tnotes.items()})
    tq = sorted(twant)
    tarms = [('noaudio', None), ('full', None), ('trunc', None), ('vote', None)] + \
            [(x, p) for p in ('cons', 'aggr') for x in ['fastv'] + PRE + S2]
    fields = ['total_s', 'prompt_s', 'encoder_s', 'fe_s', 'tower_s', 'select_s', 'prefill_s', 'prefix_s',
              'fuse_s', 'replay_s', 'peak_mem_gb', 'peak_minus_idle_gb', 'tok', 'tok_prefix', 'n_windows']
    agree = Counter()
    for (arm, p) in tarms:
        kk = key(arm, p)
        stat = Counter()
        recs = []
        for (sid, qid) in tq:
            st, v = time_outcome(td, sid, qid, kk)
            stat[st] += 1
            if st == 'ok':
                recs.append(((sid, qid), v))
                # the timed pipeline must answer as the accuracy pipeline did (same arm, same question)
                sa, _, ra = outcome(arms_of((sid, qid)), kk)
                if sa == 'ok':
                    agree['same' if int(ra['pred']) == int(v['pred']) else 'diff'] += 1
                    if int(ra['pred']) != int(v['pred']):
                        agree[f'diff:{kk}'] += 1
        cell = {'status': dict(stat), 'n_q': len(recs), 'n_stories': len({k[0] for k, _ in recs})}
        for f in fields:
            cell[f] = median([v.get(f) for _, v in recs])
        if recs:
            cell['enc_share'] = median([v['encoder_s'] / v['total_s'] for _, v in recs if v.get('total_s')])
        res['lat'][kk] = cell
        res['lat'][kk]['_by_q'] = {f'{k[0]}|{k[1]}': v['total_s'] for k, v in recs}
    res['time_acc_agreement'] = dict(agree)
    lrefs = REFS[arch] + (['full'] if arch == 'qwen2_5' else [])
    for (arm, p) in tarms:
        kk = key(arm, p)
        for rk in lrefs:
            if kk == rk:
                continue
            A, R = res['lat'][kk]['_by_q'], res['lat'][rk]['_by_q']
            both = sorted(set(A) & set(R))
            if not both:
                continue
            mr, ma = median([R[k] for k in both]), median([A[k] for k in both])
            res['speedup'][f'{kk}|{rk}'] = {'speedup': mr / ma if ma else None, 'ref_s': mr, 'arm_s': ma,
                                            'n_q': len(both), 'n_stories': len({k.split('|')[0] for k in both})}
    for kk in res['lat']:
        res['lat'][kk].pop('_by_q')
    res['completeness'] = {
        'acc_missing': sum(c['status'].get('missing', 0) for c in res['cells'].values()),
        'time_missing': sum(c['status'].get('missing', 0) for c in res['lat'].values()),
        'acc_expected_results': len(want) * len(acc_rows()), 'time_questions': len(tq)}
    res['metas'] = metas(root, arch)
    return res


# ----------------------------------------------------------------------------- formatting
def f3(x):
    return '-' if x is None else f'{x:.3f}'


def fd(c):
    if not c:
        return '-'
    return f"{c['delta']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"


def fs(x):
    if x is None:
        return '-'
    return f'{x:.2f}' if x < 100 else f'{x:.0f}'


def fx(sp):
    return '-' if not sp or sp.get('speedup') is None else f"{sp['speedup']:.2f}x"


def notok(cell, drop=('ok',)):
    s = {k: v for k, v in cell['status'].items() if k not in drop and v}
    if cell.get('same_as_full'):
        s.pop('same_as_full', None)
    return ', '.join(f'{k} {v}' for k, v in sorted(s.items())) or '0'


def trunc_is_full(c):
    present = sum(v for k, v in c['status'].items() if k != 'missing')
    return c['same_as_full'] > 0 and c['same_as_full'] == present


def fmt_tok(cell):
    t, tp = cell.get('tok'), cell.get('tok_prefix')
    if t is None:
        return '-'
    return f'{t:.0f}' + (f' / {tp:.0f}' if tp else '')


def render(R, status_line, prov, a):
    L = []
    L.append('# LongNat-ext (PREREG Addendum 3): accuracy and end-to-end latency on natural 45-60 min recordings')
    L.append('')
    L.append(f'Generated {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by `code/longnat_table_ext.py` '
             f'(bootstrap {a.boot} resamples, seed {a.seed}). **Status: {status_line}**')
    L.append('')
    L.append(prov)
    L.append('')
    L.append('Conventions:')
    L.append('- Accuracy is 4-way multiple choice from the letter logits A-D.')
    L.append('- Every Δ is arm minus reference, on the questions where both arms are `ok`. The interval is a story-clustered paired bootstrap, 95% percentile (PREREG section 6).')
    L.append('- b/c are McNemar discordant counts, with an exact two-sided p. They are not clustered, so they are descriptive.')
    L.append('- n is (stories, questions).')
    L.append('- "thinker tok" is the median token count of the final forward pass. For Triage and FastV it is shown as final / prefix (the L-layer pass over the shortlist, or over all N for FastV). For the chunk vote it is the sum over its window forwards.')
    L.append('- e2e s is the median cold end-to-end time per question: waveform in memory to answer letter, encoder included. It runs on an A100 80GB at batch 1, and no KV cache is reused across questions (PREREG section 7).')
    L.append('- Speedup is the ratio of median e2e times on the questions timed for both arms.')
    L.append('- "not ok" counts INFEASIBLE_K (K + P > MAXPOS), INFEASIBLE_N (the full N does not fit), OOM, ERR, and missing (not run yet).')
    for r in R:
        arch = r['arch']
        rp = RATIOS[arch]
        L.append('')
        refname = 'full audio' if arch == 'qwen3' else 'truncated full (primary) and 1-min chunk vote (secondary)'
        L.append(f"## {r['model']}: reference {refname}")
        L.append('')
        L.append(f"- Accuracy subset: `{r['q_rule']}` (n = {r['n_q_subset']} questions in {r['n_stories_manifest']} stories).")
        L.append(f"- Timing subset: `{r['t_rule']}` ({r['completeness']['time_questions']} questions).")
        L.append(f"- Points: cons r1/r2 = {rp['cons'][0]:.2f}/{rp['cons'][1]:.2f}; aggr {rp['aggr'][0]:.2f}/{rp['aggr'][1]:.2f}.")
        L.append('')
        if arch == 'qwen3':
            L.append('| arm | point | acc all | acc hard | Δ vs full [95% CI] | b/c (p) | n | thinker tok | e2e s | speedup vs full | not ok |')
            L.append('|---|---|---|---|---|---|---|---|---|---|---|')
        else:
            L.append('| arm | point | acc all | acc hard | Δ vs trunc [95% CI] | Δ vs vote [95% CI] | n | thinker tok | e2e s | speedup vs trunc | speedup vs vote | not ok |')
            L.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for (arm, p) in acc_rows():
            kk = key(arm, p)
            c = r['cells'][kk]
            lat = r['lat'].get(kk, {})
            nm = NAMES[arm]
            pt = '-' if p is None else p
            n = f"({c['n_stories']}, {c['n_q']})"
            if arch == 'qwen3' and arm == 'trunc' and trunc_is_full(c):
                L.append(f"| {nm} | - | = full audio: M >= N on every story run ({c['same_as_full']} questions) | | | | | | | | {notok(c)} |")
                continue
            e2e = fs(lat.get('total_s'))
            if arch == 'qwen3':
                cm = r['cmp'].get(f'{kk}|full')
                mc = cm['mcnemar'] if cm and cm.get('mcnemar') else None
                bc = f"{mc['b']}/{mc['c']} ({mc['p']:.2g})" if mc else '-'
                L.append(f"| {nm} | {pt} | {f3(c.get('acc'))} | {f3(c.get('acc_hard'))} | "
                         f"{'ref' if kk == 'full' else fd(cm)} | {bc} | {n} | {fmt_tok(c)} | {e2e} | "
                         f"{'1.00x' if kk == 'full' and lat.get('n_q') else fx(r['speedup'].get(kk + '|full'))} | {notok(c)} |")
            else:
                c1 = r['cmp'].get(f'{kk}|trunc')
                c2 = r['cmp'].get(f'{kk}|vote')
                L.append(f"| {nm} | {pt} | {f3(c.get('acc'))} | {f3(c.get('acc_hard'))} | "
                         f"{'ref' if kk == 'trunc' else fd(c1)} | {'ref' if kk == 'vote' else fd(c2)} | {n} | "
                         f"{fmt_tok(c)} | {e2e} | "
                         f"{'1.00x' if kk == 'trunc' and lat.get('n_q') else fx(r['speedup'].get(kk + '|trunc'))} | "
                         f"{'1.00x' if kk == 'vote' and lat.get('n_q') else fx(r['speedup'].get(kk + '|vote'))} | {notok(c)} |")
        if arch == 'qwen2_5':
            fc = r['cells']['full']
            L.append('')
            L.append(f"3B full audio fits only below about 21.7 min ({r['budget']['full_ok']} of {r['budget']['n_stories']} stories). "
                     "Against full on those stories (descriptive):")
            for (arm, p) in acc_rows():
                kk = key(arm, p)
                cm = r['cmp'].get(f'{kk}|full')
                if cm and arm in ('trunc', 'vote', 's2prec', 's1', 'fastv', 'noaudio'):
                    sp = r['speedup'].get(kk + '|full')
                    L.append(f"- {kk}: Δ {fd(cm)}, n ({cm['n_stories']}, {cm['n_q']})"
                             + (f"; e2e speedup vs full {fx(sp)} (n {sp['n_q']})" if sp else ''))
            if not fc['n_q']:
                L.append('- none of the stories present fits')
    # ---- primary comparisons
    L.append('')
    L.append('## Pre-registered primary comparisons (PREREG section 6)')
    for r in R:
        L.append('')
        L.append(f"**{r['model']}**")
        L.append('')
        L.append('| comparison | point | Δ [95% CI] | n | b/c (p) | note |')
        L.append('|---|---|---|---|---|---|')
        for e in r['primary']:
            c = e['cmp']
            mc = c['mcnemar'] if c and c.get('mcnemar') else None
            bc = f"{mc['b']}/{mc['c']} ({mc['p']:.2g})" if mc else '-'
            n = f"({c['n_stories']}, {c['n_q']})" if c else '-'
            note = ''
            if e['kind'] == 'reference' and 'near_lossless' in e:
                note = f"near-lossless (CI lower >= -{NI_MARGIN:.2f}): **{'yes' if e['near_lossless'] else 'no'}**"
            elif e['kind'] == 'baseline' and c:
                note = (f"ours {e['ours_acc_paired']:.3f} vs {e['ref_acc_paired']:.3f}; coverage {e['coverage']:.0%}"
                        + ('' if e['coverage'] >= COVERAGE_FLOOR else ' (below the addendum-1 floor: not eligible as headline)'))
            elif e['kind'] == 'strongest_baseline':
                note = f"**headline**: strongest same-K baseline = {e['ref']} ({e['ref_acc_paired']:.3f} on the paired set)"
            elif not c:
                note = 'no paired questions'
            label = {'reference': f"s2prec vs {e['ref']}", 'baseline': f"s2prec vs {e['ref'].split('@')[0]}",
                     'strongest_baseline': 's2prec vs strongest baseline'}[e['kind']]
            L.append(f"| {label} | {e['point']} | {fd(c)} | {n} | {bc} | {note} |")
    # ---- bins
    L.append('')
    L.append('## Per length bin (descriptive): accuracy (n questions), and Δ vs the primary reference [95% CI]')
    for r in R:
        rk0 = REFS[r['arch']][0]
        L.append('')
        L.append(f"**{r['model']}** (reference {rk0})")
        L.append('')
        L.append('| arm | point | ' + ' | '.join(f'{b} min' for b in BINS) + ' |')
        L.append('|---|---|' + '---|' * len(BINS))
        for (arm, p) in acc_rows():
            kk = key(arm, p)
            c = r['cells'][kk]
            if not c['n_q'] or (r['arch'] == 'qwen3' and arm == 'trunc' and trunc_is_full(c)):
                continue
            cols = []
            for b in BINS:
                bb = (c.get('bins') or {}).get(b, {})
                if not bb.get('n_q'):
                    cols.append('-')
                    continue
                dc = r['bins'].get(f'{kk}|{rk0}|{b}')
                cols.append(f"{bb['acc']:.3f} ({bb['n_q']})" + (f"; Δ {fd(dc)}" if dc and kk != rk0 else ''))
            L.append(f"| {kk.split('@')[0]} | {p or '-'} | " + ' | '.join(cols) + ' |')
    # ---- latency breakdown
    L.append('')
    L.append('## End-to-end latency breakdown (medians in s; A100 80GB; batch 1; cold per question and arm; encoder included; no KV reuse)')
    for r in R:
        L.append('')
        L.append(f"**{r['model']}** (timing subset `{r['t_rule']}`)")
        L.append('')
        if not any(c['n_q'] for c in r['lat'].values()):
            L.append('(no timed questions yet)')
            continue
        L.append('| arm | point | n | prompt | encoder (fe + tower) | select | prefill (prefix + replay) | total | encoder share | peak GB | thinker tok | not ok |')
        L.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for kk, c in r['lat'].items():
            arm, p = (kk.split('@') + [None])[:2]
            if not c['n_q'] and not any(v for k, v in c['status'].items() if k not in ('missing',)):
                continue
            enc = f"{fs(c.get('encoder_s'))} ({fs(c.get('fe_s'))} + {fs(c.get('tower_s'))})" if c.get('encoder_s') is not None else '-'
            pre = fs(c.get('prefill_s'))
            if c.get('prefix_s') is not None:
                pre += f" ({fs(c.get('prefix_s'))} + {fs(c.get('replay_s'))})"
            sh = '-' if c.get('enc_share') is None else f"{c['enc_share']:.0%}"
            st = ', '.join(f'{k} {v}' for k, v in sorted(c['status'].items()) if k != 'ok' and v) or '0'
            L.append(f"| {NAMES.get(arm, arm)} | {p or '-'} | ({c['n_stories']}, {c['n_q']}) | {fs(c.get('prompt_s'))} | {enc} | "
                     f"{fs(c.get('select_s'))} | {pre} | {fs(c.get('total_s'))} | {sh} | {fs(c.get('peak_mem_gb'))} | "
                     f"{fmt_tok(c)} | {st} |")
        ag = r.get('time_acc_agreement', {})
        if ag.get('same', 0) + ag.get('diff', 0):
            tot = ag.get('same', 0) + ag.get('diff', 0)
            diffs = ', '.join(f"{k[5:]} {v}" for k, v in sorted(ag.items()) if k.startswith('diff:'))
            L.append('')
            L.append(f"- Timed runs answer as the accuracy runs did on {ag.get('same', 0)}/{tot} (question, arm) pairs"
                     + (f"; they differ on {diffs}. Accuracy mode batches the same-length pre-thinker sequences, and sdpa kernels round differently by batch shape (D3/D11)." if diffs else '.'))
    # ---- paper accounting
    L.append('')
    L.append("## Beside the paper's A100 accounting (its efficiency appendix as of 2026-09-23)")
    L.append('')
    L.append("The paper's end-to-end figures were measured at fixed durations (3B: 5 and 20 min; 30B: 1 and 40 min), at that appendix's efficiency points.")
    L.append('- 3B: MCQ .50/.20, and transcription .85/.65 and .80/.50.')
    L.append('- 30B: MCQ .85/.35 (Tab. eff also has .85/.55).')
    L.append('')
    L.append("The rows above use the MCQ operating points of App. C (3B .85/.65 and .50/.35; 30B .85/.55 and .65/.35), on natural recordings of 20-60 min. Only the 30B's .85/.55 coincides with an App. E point. The ratios are therefore not expected to match, and the comparison is in kind.")
    L.append('')
    for m, t in PAPER_A100:
        L.append(f'- paper, {m}: {t}')
    for r in R:
        sp = r['speedup']
        ref = 'full' if r['arch'] == 'qwen3' else 'trunc'
        vals = [f"{p}: {fx(sp.get('s2prec@' + p + '|' + ref))}" for p in ('cons', 'aggr')]
        L.append(f"- this run, {r['model']}: Triage end to end vs {ref}: " + ', '.join(vals)
                 + (f"; vs vote: " + ', '.join(f"{p}: {fx(sp.get('s2prec@' + p + '|vote'))}" for p in ('cons', 'aggr'))
                    if r['arch'] == 'qwen2_5' else '')
                 + f"; encoder share of the reference's e2e: {'-' if r['lat'].get(ref, {}).get('enc_share') is None else format(r['lat'][ref]['enc_share'], '.0%')}")
    # ---- budget, provenance, notes
    L.append('')
    L.append('## Position budget, clamps, failures (PREREG section 4)')
    for r in R:
        b = r['budget']
        L.append('')
        L.append(f"**{r['model']}**")
        L.append('')
        L.append(f"- Stories with a story record: {b['n_stories']}.")
        L.append(f"- Full audio fits on {b['full_ok']} of them; truncation equals full on {b['trunc_equals_full']}.")
        L.append(f"- Median audio tokens per minute: {fs(b.get('tok_per_min_median'))}.")
        for p, d in sorted(b['points'].items()):
            L.append(f"- {p}: feasible on {d['feasible']} stories, INFEASIBLE_K on {d['infeasible_K']}; shortlist clamped on {d['clamped']}. "
                     f"Effective m = mK/K: min {fs(d.get('m_eff_min'))}, median {fs(d.get('m_eff_median'))}.")
        oom = sum(c['status'].get('OOM', 0) for c in r['cells'].values())
        err = sum(c['status'].get('ERR', 0) for c in r['cells'].values())
        L.append(f"- OOM results: {oom}. ERR results: {err}.")
        L.append(f"- Missing results (not run yet): {r['completeness']['acc_missing']} accuracy and {r['completeness']['time_missing']} timing.")
        for k, v in sorted(r['notes'].items()):
            L.append(f'- note: {k}: {v}')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'longnat_ext'))
    ap.add_argument('--data_root', default=None,
                    help='default: $AA_DATA_ROOT/longnat_ext, or <root>/data_mirror (manifest and READY flags only) '
                         'where the audio is not present')
    ap.add_argument('--out', default=None)
    ap.add_argument('--archs', default=','.join(ARCHS))
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out = a.out or a.root
    if a.data_root is None:
        a.data_root = os.path.join(os.environ.get('AA_DATA_ROOT', 'data'), 'longnat_ext')
        if not os.path.exists(os.path.join(a.data_root, 'manifest.json')):
            a.data_root = os.path.join(a.root, 'data_mirror')
    stories, info = load_manifest(a.data_root)
    man_fp = {s['story_id']: story_fp(s) for s in stories}
    man_path = os.path.join(a.data_root, 'manifest.json')
    full_ready = os.path.exists(os.path.join(a.data_root, 'EXT_READY'))
    R = [analyse(arch, a.root, stories, man_fp, a, a.boot) for arch in a.archs.split(',')]
    miss = sum(r['completeness']['acc_missing'] + r['completeness']['time_missing'] for r in R)
    if not full_ready:
        status = 'DRAFT: EXT_READY is absent, so the ext set is not final and supports no claim.'
    elif miss:
        status = f'PARTIAL: {miss} results are not run yet. Every Δ uses paired questions only.'
    else:
        status = 'COMPLETE'
    bins = Counter(dur_bin(s['duration_s']) for s in stories)
    nq = sum(len(s['questions']) for s in stories)
    md5s, priors = set(), set()
    for r in R:
        for m in r['metas']:
            if m['mode'] in ('acc', 'time') and m['tag'] not in ('smoke',):
                md5s.add(m['script_md5'])
                priors.add((r['arch'], m['prior_sha1']))
    bad_prior = [x for x in priors if x[1] != PRIOR_SHA1[x[0]]]
    prov = (f"- Data: `{man_path}`, sha256 {sha256_file(man_path)[:16]}..., status {info.get('status', '?')}; "
            f"{len(stories)} stories, {nq} questions; bins " + ', '.join(f'{b}: {bins.get(b, 0)}' for b in BINS) + '.\n'
            f"- Harness md5 across the tabled runs: {', '.join(sorted(x for x in md5s if x)) or '-'}.\n"
            f"- Priors: {', '.join(f'{x[0]} {x[1][:12]}' for x in sorted(priors) if x[1]) or '-'}"
            + (f" **MISMATCH {bad_prior}**" if bad_prior else ' (both are the frozen universal priors).'))
    txt = render(R, status, prov, a)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'TABLE.md'), 'w') as f:
        f.write(txt)
    with open(os.path.join(out, 'table.json'), 'w') as f:
        json.dump({'generated': datetime.datetime.now().isoformat(), 'status': status, 'full_ready': full_ready,
                   'manifest_sha256': sha256_file(man_path), 'boot': a.boot, 'seed': a.seed, 'models': R}, f,
                  indent=1, default=float)
    print(txt)


if __name__ == '__main__':
    main()
