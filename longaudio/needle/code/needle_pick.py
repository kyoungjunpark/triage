"""Q21 RERUN-A needle: the label-free operating-point pick from needle_q21.py's cal mode.

PRIMARY (what picks.json hands to the long and multi modes): the rule as the paper states it, body/04-triage.tex:25 and
appendix/C2-calibration.tex:3, applied per duration (600 s and 1200 s, where full audio fits):
  signal   answer fidelity: p = softmax over the 4 letter logits; a_full = the full-audio answer (argmax, as ask());
           fidelity of a cell on a clip = p_cell[a_full]; drop = mean_clips p_full[a_full] - mean_clips p_cell[a_full]
  split    drop scored on the WORSE of the two cal splits (item offsets 0 and 100)
  Step 1   r2 = the smallest r2 with drop(r1=1.0, r2) <= budget; none -> the gentlest r2 (largest), flagged
  Step 2   r1 = the smallest r1 with r2 < r1 < 1 and drop(r1, r2) <= budget; none -> the gentlest r1 (largest), flagged
  budgets  .08 conservative, .20 aggressive; 'under' read as <=, as pick_ops.py compares
Gold labels are never read here (the per-clip records carry them; this script opens only v and pred).
The 20-minute picks transfer to every longer duration (PROTOCOL.txt section 3: past 21.8 minutes no full-audio output
exists, so the rule cannot be applied there faithfully). Picks on the pooled 10+20-minute clips are reported, not used.

SECONDARY (report only): pick_ops.py (backup/code_0818, md5 f56856d1, copied verbatim) run by subprocess on the same cells,
once with sc = fidelity drop and once with sc = disagreement with the model's own full-audio letter (its docstring's MCQ
signal). pick_ops differs from the paper's text in Step 2 (it accepts an r1 not clearly worse than r1=1.0, within .01,
and walks r2 upward until the shipped pair meets the budget); both outcomes are printed.
"""
from __future__ import annotations
import os, sys, json, glob, argparse, subprocess, hashlib
import numpy as np

TIERS = [('conservative', 0.08), ('aggressive', 0.20)]
HERE = os.path.dirname(os.path.abspath(__file__))


def softmax4(v):
    v = np.asarray(v, float); e = np.exp(v - v.max()); return e / e.sum()


def load(cal_dir):
    fns = sorted(glob.glob(os.path.join(cal_dir, 'items', 'cal_*.json')))
    recs = [json.load(open(f)) for f in fns]
    cfg = json.load(open(os.path.join(cal_dir, 'config.json')))
    fps = {r['fp'] for r in recs}
    if fps != {cfg['fp']}:
        raise SystemExit(f'[pick] item fingerprints {fps} != config {cfg["fp"]}')
    return recs, cfg


def cell_stats(recs):
    """Per cell: mean p_full[a_full], mean p_cell[a_full], disagreement, n, context failures. Never reads gold."""
    names = sorted(recs[0]['cells'])
    pf = []
    per = {k: {'fid': [], 'dis': [], 'nctx': 0} for k in names}
    for r in recs:
        vf = r['full']['v']
        a = int(np.argmax(vf))                       # the full-audio answer: ask()'s rule
        pf.append(float(softmax4(vf)[a]))
        for k in names:
            c = r['cells'][k]
            if c['v'] is None:                       # context overflow (not expected at <= 20 min): no mass anywhere
                per[k]['fid'].append(0.0); per[k]['dis'].append(1.0); per[k]['nctx'] += 1
            else:
                per[k]['fid'].append(float(softmax4(c['v'])[a]))
                per[k]['dis'].append(float(int(np.argmax(c['v'])) != a))
    out = {'n': len(recs), 'p_full': float(np.mean(pf)), 'cells': {}}
    for k in names:
        out['cells'][k] = {'fid': float(np.mean(per[k]['fid'])), 'drop': float(np.mean(pf) - np.mean(per[k]['fid'])),
                           'dis': float(np.mean(per[k]['dis'])), 'nctx': per[k]['nctx']}
    return out


def paper_rule(drop, R1, R2, budget):
    """drop(r1, r2) -> worse-split drop, or None where the cell does not exist."""
    flags = []
    s1 = [r2 for r2 in sorted(R2) if drop(1.0, r2) is not None and drop(1.0, r2) <= budget]
    if s1:
        r2 = s1[0]
    else:
        r2 = max(R2); flags.append('step1_gentlest')
    c2 = [r1 for r1 in sorted(R1) if r2 + 1e-9 < r1 < 1.0 and drop(r1, r2) is not None]
    ok2 = [r1 for r1 in c2 if drop(r1, r2) <= budget]
    if ok2:
        r1 = ok2[0]
    elif c2:
        r1 = max(c2); flags.append('step2_gentlest')
    else:
        raise SystemExit(f'[pick] no r1 in ({r2}, 1) on the grid')
    return {'r1': r1, 'r2': r2, 'drop': drop(r1, r2), 'drop_step1': drop(1.0, r2), 'flags': flags,
            'passes_budget': drop(r1, r2) <= budget}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cal_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--transfer_dur', type=float, default=1200.0)
    a = ap.parse_args()
    recs, cfg = load(a.cal_dir)
    C = cfg['C']
    R1, R2 = C['R1'], C['R2']
    durs, offs = C['cal_durs'], C['cal_offs']
    if len(offs) != 2:
        raise SystemExit('[pick] the rule needs exactly two splits')
    want = len(durs) * len(offs) * C['cal_n']
    if len(recs) != want:
        raise SystemExit(f'[pick] {len(recs)} cal records, expected {want}')
    by = {}
    for r in recs:
        by.setdefault((float(r['dur']), int(r['offset'])), []).append(r)
    for d in durs:
        for o in offs:
            if len(by.get((float(d), int(o)), [])) != C['cal_n']:
                raise SystemExit(f'[pick] dur {d} offset {o}: {len(by.get((float(d), int(o)), []))} != {C["cal_n"]}')
    groups = {f'{int(d)}': [float(d)] for d in durs}
    groups['pooled'] = [float(d) for d in durs]
    res = {'rule': 'paper text (04-triage.tex:25, C2-calibration.tex:3); fidelity drop on the worse split; <= budget',
           'cal_config_fp': cfg['fp'], 'R1': R1, 'R2': R2, 'groups': {}}
    pick_ops = os.path.join(HERE, 'pick_ops.py')
    for g, dl in groups.items():
        st = {o: cell_stats([r for d in dl for r in by[(d, int(o))]]) for o in offs}

        def worse(key, field):
            vals = [st[o]['cells'].get(key, {}).get(field) for o in offs]
            return None if any(v is None for v in vals) else max(vals)

        def drop(r1, r2):
            return worse(f's2:{r1},{r2}', 'drop')
        gres = {'n_per_split': {str(o): st[o]['n'] for o in offs}, 'p_full': {str(o): st[o]['p_full'] for o in offs},
                'primary': {}, 'secondary': {}, 'cells': {}}
        for k in st[offs[0]]['cells']:
            gres['cells'][k] = {str(o): st[o]['cells'][k] for o in offs}
        for name, budget in TIERS:
            gres['primary'][name] = paper_rule(drop, R1, R2, budget)
        # SECONDARY: pick_ops.py verbatim, two signals
        for sig in ('drop', 'dis'):
            d = {'R1_GRID': R1, 'R2_GRID': R2, 'bench': f'needle_{g}_{sig}',
                 'cal': {'sc': {k[3:]: st[offs[0]]['cells'][k][sig] for k in st[offs[0]]['cells'] if k.startswith('s2:')}},
                 'test': {'sc': {k[3:]: st[offs[1]]['cells'][k][sig] for k in st[offs[1]]['cells'] if k.startswith('s2:')}}}
            fn = os.path.join(os.path.dirname(a.out), f'pick_ops_in_{g}_{sig}.json')
            json.dump(d, open(fn, 'w'), indent=1)
            pr = subprocess.run([sys.executable, pick_ops, fn], capture_output=True, text=True)
            if pr.returncode != 0:
                raise SystemExit(f'[pick] pick_ops failed rc {pr.returncode}: {pr.stderr[-400:]}')
            lines = [ln.split() for ln in pr.stdout.strip().splitlines() if ln.strip()]
            gres['secondary'][sig] = {'stdout': pr.stdout, 'stderr': pr.stderr,
                                      'picks': {ln[1]: {'r1': float(ln[2]), 'r2': float(ln[3]), 'sc': ln[5]} for ln in lines}}
        res['groups'][g] = gres
        print(f'== {g} (n per split ' + '/'.join(str(st[o]['n']) for o in offs) + ')')
        for name, _ in TIERS:
            p = gres['primary'][name]
            print(f'   primary {name:12s} r1 {p["r1"]} r2 {p["r2"]}  drop {p["drop"]:+.4f} (step 1 {p["drop_step1"]:+.4f})'
                  + (f'  FLAGS {",".join(p["flags"])}' if p['flags'] else ''))
        for sig in ('drop', 'dis'):
            print(f'   pick_ops sc={sig}: ' + '; '.join(f'{t} {v["r1"]}/{v["r2"]} ({v["sc"]})'
                                                   for t, v in gres['secondary'][sig]['picks'].items()))
    tg = f'{int(a.transfer_dur)}'
    if tg not in res['groups']:
        raise SystemExit(f'[pick] no {tg}-second group to transfer')
    res['transfer'] = {'from': tg, **{name: {'r1': res['groups'][tg]['primary'][name]['r1'],
                                               'r2': res['groups'][tg]['primary'][name]['r2'],
                                               'flags': res['groups'][tg]['primary'][name]['flags']} for name, _ in TIERS}}
    json.dump(res, open(a.out, 'w'), indent=1)
    print(f'transfer ({tg} s): ' + '; '.join(f'{n} {res["transfer"][n]["r1"]}/{res["transfer"][n]["r2"]}' for n, _ in TIERS))
    print('wrote', a.out, hashlib.sha1(open(a.out, 'rb').read()).hexdigest())


if __name__ == '__main__':
    main()
