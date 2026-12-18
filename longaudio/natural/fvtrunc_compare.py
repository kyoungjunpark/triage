#!/usr/bin/env python
"""PREREG Addendum 10 comparison: Triage (s2prec) minus FastV given the part that fits (fvtrunc), 3B, per point.

Gate first: on the recordings where N fits (M = N), fvtrunc's letters must match the archived fastv letters (cons
and aggr from the main set, xaggr from Addendum 9); a mismatch is reported with its share, never fixed. Then
Triage − fvtrunc and fvtrunc − trunc per point on the questions where both are ok (story-clustered paired bootstrap,
10,000 resamples, seed 0), each with its Addendum-1 coverage, and the print-rule verdict. Triage at cons and aggr
comes from the archived main set, at xaggr from Addendum 9. Loading goes through code/longnat_table.py.
"""
import os, sys, argparse

REPO = os.environ.get('AA_ROOT', '.')                    # --old_root and --new_root are under it
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import longnat_table as LT


def fmt(d):
    return '-' if d is None else f"{d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] ({d['n_stories']} stories, {d['n_q']} q)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=REPO)
    ap.add_argument('--new_root', default=os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'fvtrunc', 'longnat'))
    ap.add_argument('--x_root', default=os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'xaggr', 'longnat'))
    ap.add_argument('--old_root', default=os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'longnat'))
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    arch = 'qwen2_5'
    old_root = os.path.join(a.repo, a.old_root)
    stories, _ = LT.load_manifest(os.path.join(old_root, 'data_mirror'))
    man_fp = {s['story_id']: LT.story_fp(s) for s in stories}
    want = [(s['story_id'], q['qid']) for s in stories for q in s['questions']]   # 3B: all
    old, _, _ = LT.load_acc(old_root, arch, LT.ACC_TAGS[arch], man_fp)
    new, _, nn = LT.load_acc(os.path.join(a.repo, a.new_root), arch, ['fvtrunc'], man_fp)
    xa, _, _ = LT.load_acc(os.path.join(a.repo, a.x_root), arch, ['xaggr'], man_fp)
    A = {}
    for k in want:
        A[k] = dict(old.get(k, {'arms': {}})['arms'])
        A[k].update({x: v for x, v in xa.get(k, {'arms': {}})['arms'].items() if x.endswith('@xaggr')})
        A[k].update({x: v for x, v in new.get(k, {'arms': {}})['arms'].items() if x.startswith('fvtrunc@')})
    print(f'# Addendum 10: fvtrunc on the 3B ({len(want)} questions; fvtrunc records on {len(new)}; notes {dict(nn) or "-"})\n')

    def ok(k, kk):
        s, c, v = LT.outcome(A[k], kk)
        return (c, v) if s == 'ok' else None

    print('## Gate: recordings where N fits (M = N)\n')
    print('| point | stories | questions compared | letters differ |')
    print('|---|---|---|---|')
    gate_ok, gate_n = True, 0
    for p in ('cons', 'aggr', 'xaggr'):
        cmp_, diff, st = 0, 0, set()
        for k in want:
            f, t = ok(k, f'fvtrunc@{p}'), ok(k, f'fastv@{p}')
            if f and t and not f[1].get('truncated', True):
                cmp_ += 1
                st.add(k[0])
                diff += int(f[1].get('pred') != t[1].get('pred'))
        gate_ok &= diff == 0
        gate_n += cmp_
        print(f'| {p} | {len(st)} | {cmp_} | {diff}' + (f' ({diff / cmp_:.1%})' if cmp_ else '') + ' |')
    print('\nGate: ' + ('PENDING (nothing to compare yet)' if not gate_n else
                         'PASS (every letter matches)' if gate_ok else 'MISMATCH (reported, not fixed)') + '\n')

    print('## Triage − fvtrunc, and fvtrunc − trunc\n')
    print('| point | Triage ok | fvtrunc ok | coverage | Triage − fvtrunc [95% CI] | fvtrunc − trunc [95% CI] |')
    print('|---|---|---|---|---|---|')
    verdict = None
    for p in ('cons', 'aggr', 'xaggr'):
        n_t = sum(1 for k in want if ok(k, f's2prec@{p}'))
        n_f = sum(1 for k in want if ok(k, f'fvtrunc@{p}'))
        pr = [(k[0], ok(k, f's2prec@{p}')[0], ok(k, f'fvtrunc@{p}')[0]) for k in want
              if ok(k, f's2prec@{p}') and ok(k, f'fvtrunc@{p}')]
        pt = [(k[0], ok(k, f'fvtrunc@{p}')[0], ok(k, 'trunc')[0]) for k in want
              if ok(k, f'fvtrunc@{p}') and ok(k, 'trunc')]
        d, dt = LT.boot_delta(pr, a.boot, a.seed), LT.boot_delta(pt, a.boot, a.seed)
        print(f'| {p} | {n_t} | {n_f} | {len(pr) / max(1, n_t):.0%} | {fmt(d)} | {fmt(dt)} |')
        if p == 'aggr' and d is not None:
            verdict = d['delta']
    print('\n## Print rule (Addendum 10)\n')
    if verdict is None:
        print('PENDING: no fvtrunc@aggr pairs yet')
    elif verdict >= 0:
        print(f'Triage − fvtrunc at aggr = {verdict:+.3f} >= 0: the 3B long-audio sentence MAY add FastV to what trails Triage.')
    else:
        print(f'Triage − fvtrunc at aggr = {verdict:+.3f} < 0: nothing is added; the claim that Triage is ahead of every '
              'same-budget baseline on both Qwen models GOES TO THE AUTHOR (printed text stays until they decide).')


if __name__ == '__main__':
    main()
