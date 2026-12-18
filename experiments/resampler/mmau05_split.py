#!/usr/bin/env python3
"""The MMAU-v05.15.25 speech split for the trained-resampler re-run (App. E.2).

One definition of the split, used by perceiver_resampler_mmau05.py and runnable without
audio or torch (json + numpy only):

  items_from_json(path)   the item list the overlay's msweep_mcq.load_mmau05 returns, rebuilt from
                          mmau-test-mini.json alone: rb_key 'mmau05:<id>', rb_key order, choices stripped and
                          deduplicated case-insensitively (first copy kept), gold letter by the same exact /
                          'contained' rule as msweep_mcq._rb_mc_item. No audio is read, so it equals the
                          loader's list only when every json id has audio in test_mini.parquet; the run
                          logs show that it does ("mmau05: 1000 items joined, 0 unmatched").
  speech_split(items, n_train, n_test, seed)
                          task == 'speech' in rb_key order, one numpy default_rng(seed) permutation, the
                          first n_train to train (Perceiver and ridge), the next n_test to score.
  split_sha1(train, test) sha1 of the two key lists, the identity check the run gates on.

    python mmau05_split.py <mmau-test-mini.json> --out mmau05_speech_split.tsv   # writes the manifest

Both the training and the scored items are speech.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

LETTERS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']   # = the overlay msweep_mcq.LETTERS


def gold_and_choices(choices, answer):
    """Verbatim rule of the overlay's msweep_mcq._rb_mc_item: (deduplicated choices, gold index, rule) or None."""
    ch0 = [str(c).strip() for c in choices]
    ch, seen = [], set()
    for c in ch0:
        if c.lower() not in seen:
            seen.add(c.lower()); ch.append(c)
    low = [c.lower() for c in ch]
    a_ = str(answer).strip().lower()
    if a_ in low:
        return ch, low.index(a_), 'exact', len(ch0) - len(ch)
    hits = [i for i, c in enumerate(low) if a_ in c or c in a_]
    if len(hits) != 1:
        return None
    return ch, hits[0], 'contained', len(ch0) - len(ch)


def items_from_json(path):
    out = []
    for mt in json.load(open(path)):
        r = gold_and_choices(mt['choices'], mt['answer'])
        if r is None:
            continue
        ch, gi, rule, ndd = r
        out.append({'rb_key': 'mmau05:%s' % mt['id'], 'q': mt['question'], 'opts': ch, 'gold': LETTERS[gi],
                    'task': mt['task'], 'subcat': mt.get('sub-category'), 'rb_gold_rule': rule,
                    'rb_n_dedup': ndd})
    out.sort(key=lambda x: x['rb_key'])
    return out


def speech_split(items, n_train, n_test, seed=0):
    import numpy as np
    sp = [x for x in items if x.get('task') == 'speech']
    if n_train + n_test > len(sp):
        raise SystemExit('mmau05: only %d speech items, %d + %d requested' % (len(sp), n_train, n_test))
    order = np.random.default_rng(seed).permutation(len(sp))
    tr = [sp[int(i)] for i in order[:n_train]]
    te = [sp[int(i)] for i in order[n_train:n_train + n_test]]
    return tr, te, len(sp)


def split_sha1(tr, te):
    return hashlib.sha1(('\n'.join(x['rb_key'] for x in tr) + '\n--\n' +
                         '\n'.join(x['rb_key'] for x in te)).encode()).hexdigest()


def manifest_rows(tr, te):
    rows = []
    for j, x in enumerate(tr + te):
        rows.append({'sel_idx': j, 'role': 'train' if j < len(tr) else 'test', 'rb_key': x['rb_key'],
                     'gold': x['gold'], 'n_opts': len(x['opts']), 'n_dedup': x.get('rb_n_dedup', 0),
                     'gold_rule': x.get('rb_gold_rule', ''), 'subcat': x.get('subcat') or '',
                     'q_sha1': hashlib.sha1(str(x['q']).encode()).hexdigest()})
    return rows


COLS = ['sel_idx', 'role', 'rb_key', 'gold', 'n_opts', 'n_dedup', 'gold_rule', 'subcat', 'q_sha1']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('json')
    p.add_argument('--n_train', type=int, default=120)
    p.add_argument('--n_test', type=int, default=150)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='')
    a = p.parse_args()
    items = items_from_json(a.json)
    tr, te, nsp = speech_split(items, a.n_train, a.n_test, a.seed)
    rows = manifest_rows(tr, te)
    import collections
    print('json %s: %d scoreable items, %d speech; seed %d -> train %d, test %d, unused %d'
          % (a.json, len(items), nsp, a.seed, len(tr), len(te), nsp - len(tr) - len(te)))
    for role, xs in (('train', tr), ('test', te)):
        print('  %-5s n_opts %s  gold %s  deduplicated %d' % (
            role, dict(sorted(collections.Counter(len(x['opts']) for x in xs).items())),
            dict(sorted(collections.Counter(x['gold'] for x in xs).items())),
            sum(1 for x in xs if x.get('rb_n_dedup'))))
    print('split sha1 %s' % split_sha1(tr, te))
    if a.out:
        with open(a.out, 'w') as f:
            f.write('\t'.join(COLS) + '\n')
            for r in rows:
                f.write('\t'.join(str(r[c]) for c in COLS) + '\n')
        print('wrote ' + a.out)


if __name__ == '__main__':
    sys.exit(main())
