"""Q21 RERUN-A needle: aggregation. CPU only: it reads the per-item JSON of needle_q21.py and loads no model.

Inputs under --R (the run's results dir): selftest/, cal/, picks.json (needle_pick.py), long/, multi/, overlap/overlap.json
(needle_overlap.py, run by needle_meta.py when run.sh writes meta.json, before any GPU result). Output: --out agg.json and the printed report
(run.sh writes it to agg.txt). Each number the paper would take is printed next to its printed value.
Fatal: a missing or extra item, a record whose fingerprint differs from its mode's config, a picks.json that is not the one the
long and multi modes loaded, a picks.json made from another cal run.

Definitions, fixed before any result (PROTOCOL.txt section 4):
  accuracy       the harness's 'ok': an item counts when its arm answered every question it asks (one needle: one question;
                 k needles: all k). A context overflow counts as wrong and is also tallied as a context failure.
  tab:longaudio  old selection only (the printed files): mean over the three needle positions per duration (n 300); the mean
                 column is the mean over all 1,800 questions.
  fwd, tokens    per-item means. One-forward arms: audio tokens in the input; voting: windows and their summed tokens;
                 deployed two-stage: K kept after Stage 2, mK the shortlist, S_prefix, S_keep, and the layer-token count
                 L*S_prefix + (NL-L)*S_keep (vs NL*(prompt+tokens) per forward for the others).
  04:136         "a single forward pass over compressed audio matches per-minute window voting", judged for each deployed pick
                 separately: paired bootstrap of (arm - voting) over items, 10,000 resamples, numpy default_rng(0) per
                 comparison, pooled over the 1,800 questions and per duration. 95% CI above 0 = exceeds, containing 0 =
                 matches (the CI is printed so its width is visible), below 0 = trails.
  C1             Stage 2 minus Stage 1 at the same r2 (two-stage cell minus Stage-1-only universal cell), per item: mean and
                 paired SE; sign tests two-sided with zeros dropped (C1's own convention: 4 of 4 -> p .125; 9+ 2- -> p .065).
Usage: python needle_agg.py --R <results dir> --out <results dir>/agg.json [--no_overlap (CPU smoke only)]
"""
from __future__ import annotations
import os, sys, json, glob, argparse, hashlib, math
import numpy as np

# ------------------------------------------------------------------ printed values (paper_finding/tex, read-only)
PRINTED = {
    'longaudio': {  # appendix/D-cross-architecture.tex tab:longaudio; 20..45 min
        'durs': [1200.0, 1500.0, 1800.0, 2100.0, 2400.0, 2700.0],
        'oracle': [.847, .857, .873, .803, .800, .843], 'oracle_mean': .837,
        'full': [.730, None, None, None, None, None],
        'single': [.513, .500, .497, .410, .470, .500], 'single_mean': .482,
        'vote': [.700, .717, .740, .667, .677, .733], 'vote_mean': .706,
        'triage': [.720, .730, .733, .600, .693, .710], 'triage_mean': .698},
    'D183': {'triage_mean': .698, 'vote_mean': .706, 'we_lead_min': [20, 25, 40], 'vote_lead_min': [30, 35, 45],
             'margin_30': .007, 'margin_45': .023, 'deficit_35': -.067, 'at_40': (.693, .677),
             'fwd_fraction': 'a twentieth to a forty-fifth'},
    'multineedle': {'ks': [1, 2, 3, 4, 8], 'full': [.71, .52, .40, .38, .09], 'triage': [.74, .48, .34, .35, .09],
                    'pool': [.48, .24, .11, .08, .00], 'trunc': [.44, .16, .09, .09, .00],
                    'retention_range': '85-104%', 'pool_trunc_k2_retention': '46% and 31%', 'oracle_k1': .86, 'oracle_k8': .12},
    'C1': {'picks': {600: (.50, .25), 1200: (.50, .25), 1800: (.40, .10), 2700: (.20, .10)},
           'heldout_s2_minus_s1': {600: .033, 1200: .033, 1800: .067, 2700: .133}, 'sweep_band': (.003, .058),
           'sign_4of4_p': .125, 'se_n30': .084, 'twelve_cases': '9 positive, 1 zero, 2 negative (p .065)',
           'rule': 'label-based: reference = full audio (<= 21.8 min) or per-minute voting; r2 = smallest keep within .05 of '
                   'the reference, r1 = best-scoring shortlist at that r2; cal split 30 items, held-out 30 items'},
    'body_04_136': 'The 3B\'s context window holds 21.8 minutes of audio, and cutting the tokens 2.86x raises that to about 62 '
                   'minutes. On needle-in-a-haystack QA over six durations out to 45 minutes, a single forward pass over '
                   'compressed audio matches per-minute window voting, which needs tens of passes.',
}
B = 10000


def sha1_file(fn):
    return hashlib.sha1(open(fn, 'rb').read()).hexdigest()


def expected_keys(mode, C):
    """The driver's own key formulas (needle_q21.py main())."""
    if mode == 'selftest':
        return ['selftest']
    if mode == 'cal':
        return [f'cal_d{int(d)}_o{o}_i{o + i:03d}' for d in C['cal_durs'] for o in C['cal_offs'] for i in range(C['cal_n'])]
    if mode == 'long':
        k = [f'long_old_d{int(d)}_p{int(round(p * 100)):02d}_q{q:03d}'
             for d in C['long_durs'] for p in C['long_pos'] for q in range(C['long_n'])]
        k += [f'long_sel_d{int(d)}_p{int(round(C["selx_pos"] * 100)):02d}_q{C["selx_off"] + i:03d}'
              for d in C['selx_durs'] for i in range(C['selx_n'])]
        return k
    if mode == 'multi':
        return [f'multi_k{k}_q{q:03d}' for k in C['multi_ks'] for q in range(C['multi_n'])]
    raise ValueError(mode)


def load_mode(R, mode):
    d = os.path.join(R, mode)
    cfg = json.load(open(os.path.join(d, 'config.json')))
    recs = {}
    for fn in sorted(glob.glob(os.path.join(d, 'items', '*.json'))):
        r = json.load(open(fn))
        if r.get('fp') != cfg['fp']:
            raise SystemExit(f'[agg] {fn}: fingerprint {r.get("fp")} != the {mode} config {cfg["fp"]}')
        recs[os.path.basename(fn)[:-5]] = r
    want = expected_keys(mode, cfg['C'])
    if set(recs) != set(want) or len(want) != len(set(want)):
        miss, extra = sorted(set(want) - set(recs)), sorted(set(recs) - set(want))
        raise SystemExit(f'[agg] {mode}: {len(recs)} records, expected {len(want)}; missing {len(miss)} {miss[:4]}, '
                         f'extra {len(extra)} {extra[:4]}')
    return cfg, recs


# ------------------------------------------------------------------ arm accessors
def arm(r, name):
    a = r['arms'].get(name)
    if a is None and name.endswith('_alt'):
        a = r['arms'].get(name[:-4])   # the driver stores an _alt arm only where it differs from the harness-of-record arm
    if a is None:
        raise SystemExit(f"[agg] {r['key']}: arm {name} missing")
    return a


def ok(r, name):
    return int(bool(arm(r, name).get('ok')))


def is_ctx(r, name):
    return int(arm(r, name).get('err') == 'context')


def cost(r, name):
    a = arm(r, name)
    if name.startswith('dep_'):
        q0 = a['q'][0] if a.get('q') else {}
        return {'fwd': a.get('fwd'), 'K': q0.get('K'), 'mK': q0.get('mK'), 'S_prefix': q0.get('S'), 'S_keep': q0.get('S_keep'),
                'layer_tokens': q0.get('layer_tokens'), 'clamped': q0.get('clamped'), 'mK_unclamped': q0.get('mK_unclamped'),
                # no shortlist left = the prefix ran with mK = K (the clamp squeezed the shortlist down to the keep). When K itself
                # exceeds the position budget the clamp also returns mK = K, but then nothing ran: that is a context failure,
                # counted apart (CPU smoke, clamp pass, 2026-09-23 18:2x CDT; PROTOCOL.txt section 9)
                'no_shortlist': (q0.get('mK') == q0.get('K') and q0.get('err') is None) if q0 else None,
                'ctx': (q0.get('err') == 'context') if q0 else None}
    return {'fwd': a.get('fwd'), 'tok': a.get('tok')}


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def boot(d, seed=0):
    """Paired bootstrap of the mean difference; numpy default_rng(seed), B resamples, 95% percentile interval."""
    d = np.asarray(d, float)
    n = len(d)
    rng = np.random.default_rng(seed)
    ms = np.empty(B)
    for s in range(0, B, 500):
        m = min(500, B - s)
        ms[s:s + m] = d[rng.integers(0, n, size=(m, n))].mean(1)
    lo, hi = np.percentile(ms, [2.5, 97.5])
    verdict = 'exceeds' if lo > 0 else ('trails' if hi < 0 else 'matches')
    return {'mean': float(d.mean()), 'lo': float(lo), 'hi': float(hi), 'n': n, 'verdict': verdict}


def sign_test(pos, neg):
    """Two-sided exact sign test, zeros dropped."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = max(pos, neg)
    p = sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired(d):
    d = np.asarray(d, float)
    n = len(d)
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else None
    return {'mean': float(d.mean()), 'se': se, 'n': n, 'pos': int((d > 0).sum()), 'zero': int((d == 0).sum()), 'neg': int((d < 0).sum())}


def fmt(x, nd=3):
    return '  -  ' if x is None else f'{x:.{nd}f}'


def fsgn(x, nd=3):
    return '  -  ' if x is None else f'{x:+.{nd}f}'


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--R', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--no_overlap', action='store_true', help='CPU smoke only: no overlap.json')
    a = ap.parse_args()
    R = a.R
    out = {'printed': PRINTED}
    P = print

    # ---- load and check
    cfg_s, st = load_mode(R, 'selftest')
    cfg_c, cal = load_mode(R, 'cal')
    cfg_l, lng = load_mode(R, 'long')
    cfg_m, mul = load_mode(R, 'multi')
    picks_fn = os.path.join(R, 'picks.json')
    pk = json.load(open(picks_fn))
    psha = sha1_file(picks_fn)
    if pk['cal_config_fp'] != cfg_c['fp']:
        raise SystemExit(f'[agg] picks.json was made from cal config {pk["cal_config_fp"]}, not this run\'s {cfg_c["fp"]}')
    for nm, cfg in (('long', cfg_l), ('multi', cfg_m)):
        if cfg['picks']['file_sha1'] != psha:
            raise SystemExit(f'[agg] {nm} loaded picks.json sha1 {cfg["picks"]["file_sha1"]}, the file here is {psha}')
    smoke = bool(cfg_l.get('smoke'))
    C = cfg_l['C']
    MAXPOS = cfg_l['MAXPOS']
    cells_dep = [tuple(x) for x in cfg_l['picks']['cells_dep']]
    r2_s1 = cfg_l['picks']['r2_s1u']
    s1n = [f's1u_{r2}' for r2 in r2_s1]
    dep_r2 = {nm: r2 for nm, r1, r2 in cells_dep}
    dep_r1 = {nm: r1 for nm, r1, r2 in cells_dep}
    out['checks'] = {'counts': {'selftest': len(st), 'cal': len(cal), 'long': len(lng), 'multi': len(mul)},
                     'fingerprints': {'selftest': cfg_s['fp'], 'cal': cfg_c['fp'], 'long': cfg_l['fp'], 'multi': cfg_m['fp']},
                     'picks_sha1': psha, 'smoke': smoke, 'MAXPOS': MAXPOS, 'code_md5': cfg_l['code_md5']}
    P(f'needle agg over {R}' + ('  [CPU SMOKE: NOT A RESULT]' if smoke else ''))
    P(f'counts: selftest {len(st)}, cal {len(cal)}, long {len(lng)}, multi {len(mul)} (all equal to the expected sets); '
      f'picks.json sha1 {psha[:12]} loaded by long and multi; driver md5 {cfg_l["code_md5"][:8]}')

    # ---- selftest
    s = st['selftest']
    out['selftest'] = {'pass': s['pass'], 'A': s['A'], 'B': s['B'], 'inrun_prior': s['inrun_prior']}
    P(f"\n== self-test: A {'PASS' if s['pass'] else 'FAIL'} (fused-score rank corr {s['A']['score_rank_corr']:.6f}; top-K overlap "
      + ' '.join(f'{k}:{v:.4f}' for k, v in s['A']['topK_overlap'].items())
      + f"); B (report only) sdpa-prefix rank corr {s['B']['score_rank_corr_vs_eager']:.6f}, same answer {s['B']['same_answer']}; "
      f"in-run prior sha1 {s['inrun_prior']['sha1'][:12]} on {s['inrun_prior']['n_fit']} clips")

    # ---- picks
    out['picks'] = {'transfer': pk['transfer'], 'groups': {}}
    P('\n== label-free picks (paper rule, 04-triage.tex:25 / C2-calibration.tex:3; fidelity drop on the worse cal split)')
    for g, gr in pk['groups'].items():
        row = {}
        for tier in ('conservative', 'aggressive'):
            p_ = gr['primary'][tier]
            row[tier] = {'r1': p_['r1'], 'r2': p_['r2'], 'shortlist_over_keep': p_['r1'] / p_['r2'], 'drop': p_['drop'],
                         'flags': p_['flags'], 'passes_budget': p_['passes_budget']}
        row['pick_ops'] = {sig: gr['secondary'][sig]['picks'] for sig in gr['secondary']}
        out['picks']['groups'][g] = row
        P(f'  {g:>7s}: ' + '; '.join(f"{t} {row[t]['r1']}/{row[t]['r2']} (shortlist {row[t]['shortlist_over_keep']:.1f}x keep, "
                                     f"drop {row[t]['drop']:+.4f}{', ' + ','.join(row[t]['flags']) if row[t]['flags'] else ''})"
                                     for t in ('conservative', 'aggressive'))
          + '   | pick_ops: ' + '; '.join(f'{sig} ' + ','.join(f"{t}:{v['r1']}/{v['r2']}" for t, v in pp.items())
                                        for sig, pp in row['pick_ops'].items()))
    P(f"  transferred to every long and multi duration (from {pk['transfer']['from']} s): conservative "
      f"{pk['transfer']['conservative']['r1']}/{pk['transfer']['conservative']['r2']}, aggressive "
      f"{pk['transfer']['aggressive']['r1']}/{pk['transfer']['aggressive']['r2']}")

    # ================================================================== tab:longaudio (old selection)
    durs = [float(d) for d in C['long_durs']]
    poss = [float(p) for p in C['long_pos']]
    old = {d: [k for k, r in lng.items() if r['sel'] == 'old' and float(r['dur']) == d] for d in durs}
    old_all = [k for d in durs for k in old[d]]
    ARMS = ['oracle', 'oracle_alt', 'full', 'single', 'vote', 'vote_alt', 'tri_inrun_25'] + s1n + ['dep_cons', 'dep_aggr']
    NL = set()
    for k in old_all:
        for nm, _, _ in cells_dep:
            c = cost(lng[k], nm)
            if c.get('layer_tokens') and c.get('S_keep'):
                NL.add(int(round((c['layer_tokens'] - C['L'] * c['S_prefix']) / c['S_keep'])) + C['L'])
    if len(NL) > 1:
        raise SystemExit(f'[agg] inconsistent layer counts {NL}')
    NL = NL.pop() if NL else None
    tab = {}
    for nm in ARMS:
        row = {'acc': {}, 'acc_pos': {}, 'ctx': {}, 'fwd': {}, 'tok': {}, 'lt': {}}
        for d in durs:
            ks = old[d]
            row['acc'][d] = mean([ok(lng[k], nm) for k in ks])
            row['ctx'][d] = sum(is_ctx(lng[k], nm) for k in ks)
            row['acc_pos'][d] = {p: mean([ok(lng[k], nm) for k in ks if float(lng[k]['pos']) == p]) for p in poss}
            cs = [cost(lng[k], nm) for k in ks]
            row['fwd'][d] = mean([c.get('fwd') for c in cs])
            if nm.startswith('dep_'):
                row['tok'][d] = mean([c.get('K') for c in cs])
                # shortlist width, clamps and no-shortlist cases over the items whose prefix ran; context failures apart
                row['mK'] = row.get('mK', {}); row['mK'][d] = mean([c.get('mK') for c in cs if not c.get('ctx')])
                row['clamped'] = row.get('clamped', {}); row['clamped'][d] = sum(bool(c.get('clamped')) and not c.get('ctx') for c in cs)
                row['no_shortlist'] = row.get('no_shortlist', {}); row['no_shortlist'][d] = sum(bool(c.get('no_shortlist')) for c in cs)
                row['ctx_dep'] = row.get('ctx_dep', {}); row['ctx_dep'][d] = sum(bool(c.get('ctx')) for c in cs)
                row['lt'][d] = mean([c.get('layer_tokens') for c in cs])
            else:
                row['tok'][d] = mean([c.get('tok') for c in cs])
                if NL:
                    pl = [lng[k]['prompt_len'][0] for k in ks]
                    row['lt'][d] = mean([NL * ((c.get('tok') or 0) + (c.get('fwd') or 0) * p_) if c.get('tok') is not None else None
                                         for c, p_ in zip(cs, pl)])
        row['mean'] = mean([ok(lng[k], nm) for k in old_all])
        row['n'] = len(old_all)
        tab[nm] = row
    out['tab_longaudio'] = {'durs': durs, 'NL': NL, 'rows': {nm: {kk: ({str(d): v for d, v in vv.items()} if isinstance(vv, dict) else vv)
                                                                   for kk, vv in row.items()} for nm, row in tab.items()}}
    PL = PRINTED['longaudio']
    P(f'\n== tab:longaudio regenerated (old selection, n {len(old[durs[0]])} per duration = {len(poss)} positions x '
      f'{C["long_n"]}; mean over {len(old_all)} questions). Accuracy; printed value in brackets where the paper has one.')
    P('  ' + f'{"condition":34s}' + ''.join(f'{int(d / 60):>13d}' for d in durs) + '       mean')
    pmap = {'oracle': 'oracle', 'full': 'full', 'single': 'single', 'vote': 'vote', 'tri_inrun_25': 'triage'}
    label = {'oracle': 'oracle span (harness: nominal rate)', 'oracle_alt': 'oracle span (measured rate)',
             'full': 'chunked, full audio', 'single': 'single call (default)', 'vote': 'voting (harness: 1500-tok windows)',
             'vote_alt': 'voting (measured 1-min windows)', 'tri_inrun_25': 'printed Triage row (S1 in-run, .25)',
             'dep_cons': f'DEPLOYED cons {dep_r1["dep_cons"]}/{dep_r2["dep_cons"]}',
             'dep_aggr': f'DEPLOYED aggr {dep_r1["dep_aggr"]}/{dep_r2["dep_aggr"]}'}
    for r2, n_ in zip(r2_s1, s1n):
        label[n_] = f'Stage 1 only (universal), {r2}'
    for nm in ARMS:
        row = tab[nm]
        cells = []
        for i, d in enumerate(durs):
            pv = None
            if nm in pmap and d in PL['durs']:
                pv = PL[pmap[nm]][PL['durs'].index(d)]
            cells.append(f'{fmt(row["acc"][d])}' + (f' [{pv:.3f}]' if pv is not None else '        '))
        pm = PL.get(pmap.get(nm, '') + '_mean')
        P(f'  {label[nm]:34s}' + ' '.join(f'{c:>12s}' for c in cells) + f'  {fmt(row["mean"])}' + (f' [{pm:.3f}]' if pm else ''))
    P('  context failures (of ' + str(len(old[durs[0]])) + ' per duration): ' + '; '.join(
        f'{nm} ' + '/'.join(str(tab[nm]['ctx'][d]) for d in durs) for nm in ARMS if any(tab[nm]['ctx'][d] for d in durs)))
    P('  per-item cost (fwd | audio tokens | layer-tokens, NL ' + str(NL) + '), by duration:')
    for nm in ['vote', 'vote_alt', 'full', 'single', 'tri_inrun_25'] + s1n + ['dep_cons', 'dep_aggr']:
        row = tab[nm]
        extra = ''
        if nm.startswith('dep_'):
            extra = '  shortlist mK ' + '/'.join(fmt(row['mK'][d], 0) for d in durs) + ' (prefix ran); clamped ' + '/'.join(
                str(row['clamped'][d]) for d in durs) + '; no shortlist ' + '/'.join(str(row['no_shortlist'][d]) for d in durs) + (
                '; context failures (K over the budget) ' + '/'.join(str(row['ctx_dep'][d]) for d in durs))
        P(f'    {label[nm]:34s} fwd ' + '/'.join(fmt(row['fwd'][d], 1) for d in durs) + ' | tok ' + '/'.join(
            fmt(row['tok'][d], 0) for d in durs) + ' | lt ' + '/'.join(
            (f'{row["lt"][d] / 1e6:.2f}M' if row['lt'].get(d) else '-') for d in durs) + extra)
    P('  per position (15/50/85%) for voting and the deployed picks:')
    for nm in ['vote', 'tri_inrun_25', 'dep_cons', 'dep_aggr']:
        P(f'    {label[nm]:34s} ' + '  '.join(f'{int(d / 60)}: ' + '/'.join(fmt(tab[nm]['acc_pos'][d][p]) for p in poss) for d in durs))

    # ---- D:183 numbers and the 04:136 judgment
    out['D183'] = {}
    out['judgment_04_136'] = {}
    P('\n== D:183 numbers (one-forward arm vs voting, harness-of-record voting) and the 04:136 judgment')
    cand = ['dep_cons', 'dep_aggr'] + [n_ for n_ in s1n if n_.endswith('_0.25')] + ['tri_inrun_25']
    for nm in cand:
        per = {}
        for d in durs:
            ks = old[d]
            dd = [ok(lng[k], nm) - ok(lng[k], 'vote') for k in ks]
            per[d] = {'arm': tab[nm]['acc'][d], 'vote': tab['vote']['acc'][d], 'diff': float(np.mean(dd)),
                      'fwd_ratio_vote_over_arm': (tab['vote']['fwd'][d] / tab[nm]['fwd'][d]) if tab[nm]['fwd'][d] else None,
                      'boot': boot(dd, 0)}
        dall = [ok(lng[k], nm) - ok(lng[k], 'vote') for k in old_all]
        pooled = boot(dall, 0)
        lead = [int(d / 60) for d in durs if per[d]['diff'] > 0]
        trail = [int(d / 60) for d in durs if per[d]['diff'] < 0]
        tie = [int(d / 60) for d in durs if per[d]['diff'] == 0]
        rec = {'arm_mean': tab[nm]['mean'], 'vote_mean': tab['vote']['mean'], 'pooled': pooled, 'per_dur': {str(d): v for d, v in per.items()},
               'arm_leads_min': lead, 'vote_leads_min': trail, 'ties_min': tie}
        out['D183'][nm] = rec
        P(f'  {label[nm]:34s} mean {fmt(tab[nm]["mean"])} vs voting {fmt(tab["vote"]["mean"])}: diff {fsgn(pooled["mean"])} '
          f'[{pooled["lo"]:+.3f}, {pooled["hi"]:+.3f}] -> {pooled["verdict"].upper()}; arm leads at {lead} min, voting at {trail}'
          + (f', tie at {tie}' if tie else ''))
        P('      per duration diff [95% CI] ' + '  '.join(f'{int(d / 60)}: {per[d]["diff"]:+.3f} [{per[d]["boot"]["lo"]:+.3f},'
                                                         f'{per[d]["boot"]["hi"]:+.3f}] {per[d]["boot"]["verdict"][0]}' for d in durs))
        P('      voting forwards per arm forward ' + '/'.join(fmt(per[d]['fwd_ratio_vote_over_arm'], 1) for d in durs))
        if nm in ('dep_cons', 'dep_aggr'):
            out['judgment_04_136'][nm] = {'pooled': pooled, 'per_dur': {str(d): per[d]['boot'] for d in durs}}
    P('  printed: Triage .698 vs voting .706; we lead at 20, 25, 40; voting by .007 at 30 and .023 at 45; -.067 at 35; .693 vs .677 at 40')

    # context limits
    full_len = [k for k in old_all if (lng[k]['N'] >= int(round(25 * float(lng[k]['dur']))))]
    tps = float(np.median([lng[k]['TPS'] for k in (full_len or old_all)]))
    pl_med = float(np.median([lng[k]['prompt_len'][0] for k in old_all]))
    lim_full = (MAXPOS - pl_med) / tps / 60
    lim = {'tps_median': tps, 'prompt_len_median': pl_med, 'MAXPOS': MAXPOS, 'full_audio_min': lim_full}
    for nm, r1, r2 in cells_dep:
        lim[nm] = {'r1': r1, 'r2': r2, 'shortlist_binds_min (limit / r1)': lim_full / r1, 'keep_only_min (limit / r2)': lim_full / r2,
                   'first_clamped_duration_min': next((int(d / 60) for d in durs if tab[nm]['clamped'][d]), None)}
    out['context_limits'] = lim
    P(f'  context limit: full audio {lim_full:.2f} min (MAXPOS {MAXPOS}, median prompt {pl_med:.0f}, {tps:.2f} tok/s); '
      + '; '.join(f'{nm} {lim[nm]["shortlist_binds_min (limit / r1)"]:.1f} min at the shortlist r1 {lim[nm]["r1"]} '
                  f'({lim[nm]["keep_only_min (limit / r2)"]:.1f} min if only the final keep r2 {lim[nm]["r2"]} counted); first clamped '
                  f'duration {lim[nm]["first_clamped_duration_min"]}' for nm, _, _ in cells_dep))
    P('  (body/04-triage.tex:136: "cutting the tokens 2.86x raises that to about 62 minutes": the two-stage deployment runs '
      'layers 0..L-1 on the shortlist, so its limit is set by r1, not r2)')

    # ================================================================== SEL extension (30/45 min, C1's items)
    sel = {float(d): [k for k, r in lng.items() if r['sel'] == 'sel' and float(r['dur']) == float(d)] for d in C['selx_durs']}
    out['sel_ext'] = {}
    P(f'\n== SEL extension (needle_v2 items, offset {C["selx_off"]}, n {C["selx_n"]} per duration, needle at {C["selx_pos"]}): accuracy')
    arms_sel = ['full', 'single', 'oracle', 'vote', 'vote_alt', 'tri_inrun_25'] + s1n + ['dep_cons', 'dep_aggr']
    for d, ks in sel.items():
        row = {nm: mean([ok(lng[k], nm) for k in ks]) for nm in arms_sel}
        row['ctx_full'] = sum(is_ctx(lng[k], 'full') for k in ks)
        out['sel_ext'][str(d)] = row
        P(f'  {int(d / 60)} min: ' + '  '.join(f'{nm} {fmt(row[nm])}' for nm in arms_sel) + f'  (full context failures {row["ctx_full"]})')

    # ================================================================== tab:multineedle
    ks_ = [int(k) for k in C['multi_ks']]
    mk = {k: [kk for kk, r in mul.items() if int(r['k']) == k] for k in ks_}
    ARMS_M = ['full', 'tri_inrun_25', 'pool_25', 'trunc_25'] + s1n + ['dep_cons', 'dep_aggr', 'oracle']
    PM = PRINTED['multineedle']
    pmm = {'full': 'full', 'tri_inrun_25': 'triage', 'pool_25': 'pool', 'trunc_25': 'trunc'}
    tabm = {}
    for nm in ARMS_M:
        tabm[nm] = {'acc': {k: mean([ok(mul[kk], nm) for kk in mk[k]]) for k in ks_},
                    'ctx': {k: sum(is_ctx(mul[kk], nm) for kk in mk[k]) for k in ks_}}
        tabm[nm]['retention'] = {k: (tabm[nm]['acc'][k] / tabm['full']['acc'][k]) if tabm['full']['acc'][k] else None for k in ks_}
    out['tab_multineedle'] = {'ks': ks_, 'n_per_k': {k: len(mk[k]) for k in ks_},
                              'rows': {nm: {f: {str(k): v for k, v in row[f].items()} for f in row} for nm, row in tabm.items()}}
    lm = dict(label, pool_25='uniform pooling .25', trunc_25='truncation .25', oracle='oracle (first needle; excluded row)',
              full='full audio (reference)')
    P(f'\n== tab:multineedle regenerated ({int(C["multi_dur"] / 60)} min, all k needles required, n {len(mk[ks_[0]])} per k): '
      f'accuracy [printed] and retention of full audio')
    P('  ' + f'{"condition":34s}' + ''.join(f'{"k=" + str(k):>20s}' for k in ks_))
    for nm in ARMS_M:
        cells = []
        for k in ks_:
            pv = PM[pmm[nm]][PM['ks'].index(k)] if nm in pmm and k in PM['ks'] else None
            rt = tabm[nm]['retention'][k]
            cells.append(f'{fmt(tabm[nm]["acc"][k], 2)}' + (f' [{pv:.2f}]' if pv is not None else '       ')
                         + (f' {100 * rt:4.0f}%' if (rt is not None and nm != 'full') else '      '))
        P(f'  {lm[nm]:34s}' + ''.join(f'{c:>20s}' for c in cells))
    for nm in ['tri_inrun_25', 'dep_cons', 'dep_aggr'] + s1n:
        rts = [tabm[nm]['retention'][k] for k in ks_ if tabm[nm]['retention'][k] is not None]
        if rts:
            P(f'  retention range {lm[nm]}: {100 * min(rts):.0f}-{100 * max(rts):.0f}% (printed Triage 85-104%)')
    if 2 in ks_:
        P(f"  content-blind at k=2: pooling {100 * (tabm['pool_25']['retention'][2] or 0):.0f}%, truncation "
          f"{100 * (tabm['trunc_25']['retention'][2] or 0):.0f}% (printed 46% and 31%)")
    P('  oracle (first needle only, excluded from the printed table): ' + '/'.join(fmt(tabm['oracle']['acc'][k], 2) for k in ks_)
      + ' (printed .86 at k=1 -> .12 at k=8)')

    # ================================================================== C1 numbers
    P('\n== C1 (appendix/C1-design-sweeps.tex:57-63) under the label-free rule and all-row Stage 2')
    c1 = {'picks': {}, 'insample': {}, 'sel_ext': {}, 'all_cells': {}, 'label_rule_reading': {}}
    Cc = cfg_c['C']
    offs = [int(o) for o in Cc['cal_offs']]
    for g in [str(int(d)) for d in Cc['cal_durs']]:
        gp = pk['groups'][g]['primary']
        c1['picks'][g] = {t: {'r1': gp[t]['r1'], 'r2': gp[t]['r2'], 'ratio': gp[t]['r1'] / gp[t]['r2'], 'flags': gp[t]['flags']}
                          for t in ('conservative', 'aggressive')}
    P('  picks: ' + '; '.join(f"{int(g) // 60} min cons {v['conservative']['r1']}/{v['conservative']['r2']} "
                             f"({v['conservative']['ratio']:.1f}x), aggr {v['aggressive']['r1']}/{v['aggressive']['r2']} "
                             f"({v['aggressive']['ratio']:.1f}x)" for g, v in c1['picks'].items())
      + f"; longer durations: the {int(pk['transfer']['from']) // 60}-min picks (no full-audio output exists there, so the rule "
        f"cannot be applied faithfully). Printed (label rule): .50/.25 at 10 and 20 min, .40/.10 at 30, .20/.10 at 45")
    for d in [float(x) for x in Cc['cal_durs']]:
        g = str(int(d))
        for o in offs:
            ks = [k for k, r in cal.items() if float(r['dur']) == d and int(r['offset']) == o]
            for t in ('conservative', 'aggressive'):
                r1, r2 = c1['picks'][g][t]['r1'], c1['picks'][g][t]['r2']
                dd = [int(bool(cal[k]['cells'][f's2:{r1},{r2}']['ok'])) - int(bool(cal[k]['cells'][f's1u:{r2}']['ok'])) for k in ks]
                c1['insample'][f'{g}_o{o}_{t}'] = paired(dd)
            for pair_key in [kk for kk in cal[ks[0]]['cells'] if kk.startswith('s2:')]:
                r1s, r2s = pair_key[3:].split(',')
                dd = [int(bool(cal[k]['cells'][pair_key]['ok'])) - int(bool(cal[k]['cells'][f's1u:{float(r2s)}']['ok'])) for k in ks]
                nosl = sum(cal[k]['cells'][pair_key].get('mK') == cal[k]['cells'][pair_key].get('K')
                           and cal[k]['cells'][pair_key].get('err') is None for k in ks)
                c1['all_cells'][f'{g}_o{o}_{r1s},{r2s}'] = dict(paired(dd), no_shortlist_items=int(nosl))
    P('  Stage 2 minus Stage 1 at the picked pair, per cal split (in-sample: the picks were chosen, without labels, on these clips):')
    for kk, v in c1['insample'].items():
        P(f'    {kk:28s} {v["mean"]:+.3f} (SE {fmt(v["se"])}, n {v["n"]}; +{v["pos"]} ={v["zero"]} -{v["neg"]})')
    for d, ks in sel.items():
        for nm, r1, r2 in cells_dep:
            dd = [ok(lng[k], nm) - ok(lng[k], f's1u_{r2}') for k in ks]
            c1['sel_ext'][f'{int(d)}_{nm}'] = dict(paired(dd), r1=r1, r2=r2,
                                                   clamped=sum(bool(cost(lng[k], nm).get('clamped')) and not cost(lng[k], nm).get('ctx')
                                                               for k in ks),
                                                   no_shortlist=sum(bool(cost(lng[k], nm).get('no_shortlist')) for k in ks),
                                                   ctx_dep=sum(is_ctx(lng[k], nm) for k in ks),
                                                   ctx_s1=sum(is_ctx(lng[k], f's1u_{r2}') for k in ks))
    P('  Stage 2 minus Stage 1 on the SEL extension (transferred picks; same base articles as cal split ' + str(C['selx_off'])
      + ', different streams):')
    for kk, v in c1['sel_ext'].items():
        P(f'    {kk:28s} {v["mean"]:+.3f} (SE {fmt(v["se"])}, n {v["n"]}; +{v["pos"]} ={v["zero"]} -{v["neg"]}; '
          f'shortlist clamped on {v["clamped"]}, none left on {v["no_shortlist"]}; context failures: two-stage {v["ctx_dep"]}, '
          f'Stage 1 {v["ctx_s1"]})')
    signs = [np.sign(v['mean']) for v in c1['all_cells'].values()]
    npos, nzero, nneg = int(sum(x > 0 for x in signs)), int(sum(x == 0 for x in signs)), int(sum(x < 0 for x in signs))
    c1['all_cells_tally'] = {'cases': len(signs), 'pos': npos, 'zero': nzero, 'neg': nneg, 'sign_p_two_sided': sign_test(npos, nneg)}
    P(f'  every two-stage cell vs Stage 1 at its r2 (each duration x split x pair, mean over its clips): {len(signs)} cases, '
      f'{npos} positive, {nzero} zero, {nneg} negative, sign test p {sign_test(npos, nneg):.3f} (two-sided)')
    for kk in sorted(c1['all_cells']):
        v = c1['all_cells'][kk]
        if v['no_shortlist_items']:
            P(f'    {kk}: no shortlist left on {v["no_shortlist_items"]} clips')
    # C1's printed label rule, one reading (report only): cal split = first offset, held-out = second
    for d in [float(x) for x in Cc['cal_durs']]:
        g = str(int(d))
        ksc = [k for k, r in cal.items() if float(r['dur']) == d and int(r['offset']) == offs[0]]
        ksh = [k for k, r in cal.items() if float(r['dur']) == d and int(r['offset']) == offs[1]]
        accf = mean([int(bool(cal[k]['full']['ok'])) for k in ksc])
        pick = None
        for r2 in sorted(Cc['R2']):
            accs = {r1: mean([int(bool(cal[k]['cells'][f's2:{r1},{r2}']['ok'])) for k in ksc]) for r1 in Cc['R1'] if r2 < r1}
            if not accs:
                continue
            best = max(accs.values())
            if best >= accf - 0.05:
                r1b = min(r1 for r1, v in accs.items() if v == best)
                pick = (r1b, r2)
                break
        rec = {'reading': 'r2 = the smallest r2 whose best two-stage cell is within .05 of full audio on the first split; r1 = the '
                          'best-scoring (tightest on ties) r1 there; evaluated on the second split', 'full_acc_cal': accf, 'pick': pick}
        if pick:
            r1, r2 = pick
            dd = [int(bool(cal[k]['cells'][f's2:{r1},{r2}']['ok'])) - int(bool(cal[k]['cells'][f's1u:{r2}']['ok'])) for k in ksh]
            rec['heldout_s2_minus_s1'] = paired(dd)
        c1['label_rule_reading'][g] = rec
        P(f'  C1 label rule, one reading (report only), {int(d) // 60} min: pick {pick}' + (
            f', held-out S2-S1 {rec["heldout_s2_minus_s1"]["mean"]:+.3f} (SE {fmt(rec["heldout_s2_minus_s1"]["se"])})' if pick else ''))
    out['C1'] = c1

    # ================================================================== base-disjoint subset (SECONDARY) and plan checks
    if a.no_overlap:
        if not smoke:
            raise SystemExit('[agg] --no_overlap is for the CPU smoke only')
        out['overlap'] = None
        P('\n(no overlap.json: CPU smoke)')
    else:
        ov = json.load(open(os.path.join(R, 'overlap', 'overlap.json')))
        OI = ov['items']
        mism = {m: sum(1 for k, r in recs.items() if k in OI and int(r['N']) != int(OI[k]['N_pred']))
                for m, recs in (('cal', cal), ('long', lng), ('multi', mul))}
        missing = {m: sum(1 for k in recs if k not in OI) for m, recs in (('cal', cal), ('long', lng), ('multi', mul))}
        disj = lambda k: not any(OI[k]['base_in_fit'])
        sub = {}
        dl = [k for k in old_all if disj(k)]
        sub['longaudio_n'] = len(dl)
        for nm in ['vote', 'tri_inrun_25', 'dep_cons', 'dep_aggr'] + s1n:
            sub[f'longaudio_{nm}'] = mean([ok(lng[k], nm) for k in dl])
        for nm in ['dep_cons', 'dep_aggr']:
            sub[f'longaudio_{nm}_minus_vote'] = boot([ok(lng[k], nm) - ok(lng[k], 'vote') for k in dl], 0) if dl else None
        for k_ in ks_:
            kl = [kk for kk in mk[k_] if disj(kk)]
            sub[f'multi_k{k_}_n'] = len(kl)
            for nm in ['full', 'tri_inrun_25', 'dep_cons', 'dep_aggr'] + s1n:
                sub[f'multi_k{k_}_{nm}'] = mean([ok(mul[kk], nm) for kk in kl])
        out['overlap'] = {'n_mismatch_N_vs_plan': mism, 'n_missing_in_plan': missing, 'dup': {m: sum(bool(r['dup']) for r in recs.values())
                          for m, recs in (('cal', cal), ('long', lng), ('multi', mul))}, 'base_disjoint': sub,
                          'fit_articles': len(ov['fit_articles'])}
        P(f'\n== plan checks: N differs from the pre-run plan on {mism} items (missing from the plan {missing}); '
          f'dup fillers {out["overlap"]["dup"]}')
        if any(mism.values()) or any(missing.values()):
            P('   WARNING: the run did not build the streams the plan predicted; the base-disjoint subset below is then approximate')
        P(f'== SECONDARY, base-disjoint subset (no answer-bearing article among the universal prior\'s {len(ov["fit_articles"])} RACE fit '
          f'articles): tab:longaudio n {len(dl)}: ' + '  '.join(f'{nm} {fmt(sub[f"longaudio_{nm}"])}'
                                                          for nm in ['vote', 'tri_inrun_25', 'dep_cons', 'dep_aggr'] + s1n))
        for nm in ['dep_cons', 'dep_aggr']:
            b_ = sub[f'longaudio_{nm}_minus_vote']
            if b_:
                P(f'   {nm} - vote {b_["mean"]:+.3f} [{b_["lo"]:+.3f}, {b_["hi"]:+.3f}] {b_["verdict"]}')
        P('   multi: ' + '  '.join(f'k={k_} (n {sub[f"multi_k{k_}_n"]}) ' + '/'.join(fmt(sub[f"multi_k{k_}_{nm}"], 2)
                                                                           for nm in ['full', 'tri_inrun_25', 'dep_cons', 'dep_aggr'])
                                   for k_ in ks_) + '  (full / printed-row reproduction / cons / aggr)')

    with open(a.out + '.tmp', 'w') as f:
        json.dump(out, f, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    os.replace(a.out + '.tmp', a.out)
    P(f'\nwrote {a.out} sha1 {sha1_file(a.out)}')


if __name__ == '__main__':
    main()
