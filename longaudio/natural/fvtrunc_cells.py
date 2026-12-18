#!/usr/bin/env python
"""Tab. longnat (b) cells for the Addendum 10 arm: fvtrunc accuracy per point over its ok questions, and its Delta
against truncation (the panel's reference), story-clustered paired bootstrap, 10,000 resamples, seed 0 -- the same
cell definitions code/longnat_table.py uses for every other row. Loads exactly as fvtrunc_compare.py does.
"""
import os, sys, argparse
import numpy as np

REPO = os.environ.get('AA_ROOT', '.')                    # --old_root and --new_root are under it
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import longnat_table as LT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=REPO)
    ap.add_argument('--new_root', default=os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'fvtrunc', 'longnat'))
    ap.add_argument('--old_root', default=os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'longnat'))
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    arch = 'qwen2_5'
    old_root = os.path.join(a.repo, a.old_root)
    stories, _ = LT.load_manifest(os.path.join(old_root, 'data_mirror'))
    man_fp = {s['story_id']: LT.story_fp(s) for s in stories}
    want = [(s['story_id'], q['qid']) for s in stories for q in s['questions']]
    old, _, _ = LT.load_acc(old_root, arch, LT.ACC_TAGS[arch], man_fp)
    new, _, _ = LT.load_acc(os.path.join(a.repo, a.new_root), arch, ['fvtrunc'], man_fp)
    A = {}
    for k in want:
        A[k] = dict(old.get(k, {'arms': {}})['arms'])
        A[k].update({x: v for x, v in new.get(k, {'arms': {}})['arms'].items() if x.startswith('fvtrunc@')})

    def ok(k, kk):
        s, c, _ = LT.outcome(A[k], kk)
        return c if s == 'ok' else None

    print('| point | arm | acc | ok q | stories | Delta vs trunc [95% CI] |')
    print('|---|---|---|---|---|---|')
    for p in ('cons', 'aggr'):
        for arm in (f'fvtrunc@{p}', f's2prec@{p}'):
            v = [(k, ok(k, arm)) for k in want if ok(k, arm) is not None]
            pr = [(k[0], c, ok(k, 'trunc')) for k, c in v if ok(k, 'trunc') is not None]
            d = LT.boot_delta(pr, a.boot, a.seed)
            print(f"| {p} | {arm} | {np.mean([c for _, c in v]):.3f} | {len(v)} | {len({k[0] for k, _ in v})} | "
                  f"{d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] ({d['n_stories']} st, {d['n_q']} q) |")


if __name__ == '__main__':
    main()
