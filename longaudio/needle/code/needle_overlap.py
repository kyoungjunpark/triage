"""Q21 RERUN-A needle: which articles every planned stream contains, written BEFORE any GPU result (CPU only, no weights).

For each item the run will score (cal, long old selection, long SEL extension, multi) it rebuilds the stream exactly as
needle_q21.py does (same selection and placement functions, imported; article lengths from the audio headers, the rule
precheck_pool.py verified against the processor) and records:
  bases, fillers used, dup (a filler that is also an answer-bearing article: possible only in the old selection),
  predicted N (chunked encoding in 300-s windows) and whether the stream is short of its nominal duration,
  base_in_fit / n_fillers_in_fit / n_articles_in_fit: overlap with the universal prior's RACE fit articles,
  in-run prior overlap: items[:40] vs the pool (disjoint by construction; checked).
The universal prior's RACE fit articles are rebuilt as race_mech_collect.py does (standard_split, FIT_N race = 100):
first 100 questions in json order, among existing audio, whose article is among the first 100 sorted article paths.
Output: <out>/overlap.json and a printed summary. needle_agg.py uses it for the SECONDARY base-disjoint subset.
"""
from __future__ import annotations
import os, sys, json, argparse, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from needle_q21 import C, select_old, select_sel, plan_stream, load_race      # the run's own selection code
from precheck_pool import n16, tok_chunked                                     # verified length and token rules

FIT_N_RACE = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default=os.environ.get('AA_DATA_ROOT', 'data'))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    AM = os.path.join(a.data_root, 'audiomarathon', 'race_audio')
    b = json.load(open(os.path.join(AM, 'race_benchmark.json')))
    bex = [it for it in b if os.path.exists(os.path.join(AM, it['audio_path']))]
    arts = sorted({it['audio_path'] for it in bex})
    tset = set(arts[:FIT_N_RACE])
    fit_items = [it for it in bex if it['audio_path'] in tset][:max(40, FIT_N_RACE)]
    fit_aps = sorted({it['audio_path'] for it in fit_items})
    FIT = set(fit_aps)
    if len(fit_items) != 100:
        raise SystemExit(f'[overlap] {len(fit_items)} fit questions, expected 100')
    _, items = load_race(a.data_root, C['n_train'] + 400)
    train, pool = items[:C['n_train']], items[C['n_train']:]
    SEL = np.random.default_rng(12345).permutation(max(1, len(pool) - C['need_max_sel']))
    tr_in_pool = len({it['audio_path'] for it in train} & {it['audio_path'] for it in pool})
    lens = {it['audio_path']: n16(it['audio_path']) for it in items}
    step = 300 * 16000

    plan = []
    for dur in C['cal_durs']:
        for off in C['cal_offs']:
            for i in range(C['cal_n']):
                plan.append(('cal', 'sel', dur, C['cal_pos'], off + i, 1, f'cal_d{int(dur)}_o{off}_i{off + i:03d}'))
    for dur in C['long_durs']:
        for pos in C['long_pos']:
            for qi in range(C['long_n']):
                plan.append(('long', 'old', dur, pos, qi, 1, f'long_old_d{int(dur)}_p{int(round(pos * 100)):02d}_q{qi:03d}'))
    for dur in C['selx_durs']:
        for i in range(C['selx_n']):
            qi = C['selx_off'] + i
            plan.append(('long', 'sel', dur, C['selx_pos'], qi, 1, f'long_sel_d{int(dur)}_p{int(round(C["selx_pos"] * 100)):02d}_q{qi:03d}'))
    for k in C['multi_ks']:
        for qi in range(C['multi_n']):
            plan.append(('multi', 'old', C['multi_dur'], C['multi_pos'], qi, k, f'multi_k{k}_q{qi:03d}'))

    recs = {}
    for mode, sel, dur, pos, qi, k, key in plan:
        bases, fillers = select_old(pool, qi, dur, k) if sel == 'old' else select_sel(pool, SEL, qi, dur, k)
        order, tgt_idx, used = plan_stream(lens, bases, fillers, dur, pos)
        n = min(sum(lens[x] for x in order), int(dur * 16000))
        N = tok_chunked(n, step)
        bp = [x['audio_path'] for x in bases]
        recs[key] = {'mode': mode, 'sel': sel, 'dur': dur, 'pos': pos, 'qi': qi, 'k': k, 'bases': bp,
                     'fillers_used': used, 'dup': any(u in set(bp) for u in used), 'N_pred': N,
                     'short': N < int(round(25 * dur)), 'base_in_fit': [x in FIT for x in bp],
                     'n_fillers_in_fit': sum(u in FIT for u in used), 'n_articles_in_fit': sum(x in FIT for x in order),
                     'n_articles': len(order)}

    def summ(keys):
        rs = [recs[k] for k in keys]
        return {'n': len(rs), 'dup': sum(r['dup'] for r in rs), 'short': sum(r['short'] for r in rs),
                'base_in_fit_any': sum(any(r['base_in_fit']) for r in rs),
                'base_disjoint': sum(not any(r['base_in_fit']) for r in rs),
                'no_fit_article_at_all': sum(r['n_articles_in_fit'] == 0 for r in rs),
                'mean_articles_in_fit': float(np.mean([r['n_articles_in_fit'] for r in rs])),
                'mean_articles': float(np.mean([r['n_articles'] for r in rs]))}

    groups = {}
    for key, r in recs.items():
        g = f"{r['mode']}_{r['sel']}_d{int(r['dur'])}" + (f"_k{r['k']}" if r['mode'] == 'multi' else '')
        groups.setdefault(g, []).append(key)
    summary = {g: summ(ks) for g, ks in sorted(groups.items())}
    base_old = {x for r in recs.values() if r['sel'] == 'old' for x in r['bases']}
    base_sel = {x for r in recs.values() if r['sel'] == 'sel' for x in r['bases']}
    cal_bases = {o: {x for r in recs.values() if r['mode'] == 'cal' and r['qi'] // 100 == o // 100 for x in r['bases']}
                 for o in C['cal_offs']}
    out = {'fit_n_race': FIT_N_RACE, 'n_fit_questions': len(fit_items), 'fit_articles': fit_aps,
           'n_items': len(items), 'train_in_pool': tr_in_pool, 'pool': len(pool), 'SEL_len': int(len(SEL)),
           'bases_old': len(base_old), 'bases_sel': len(base_sel), 'bases_old_and_sel': len(base_old & base_sel),
           'cal_split_bases_shared': len(cal_bases[C['cal_offs'][0]] & cal_bases[C['cal_offs'][1]]),
           'summary': summary, 'items': recs}
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, 'overlap.json')
    json.dump(out, open(fn, 'w'), indent=1)
    print(f'universal prior RACE fit: {len(fit_items)} questions over {len(fit_aps)} articles; RACE articles {len(items)}, '
          f'train {len(train)} (in pool: {tr_in_pool}), pool {len(pool)}, SEL {len(SEL)}')
    print(f'answer-bearing articles: old selection {len(base_old)}, SEL {len(base_sel)}, both {len(base_old & base_sel)}; '
          f'cal splits share {out["cal_split_bases_shared"]} base articles')
    for g, s in summary.items():
        print(f'  {g:26s} n {s["n"]:4d}  dup {s["dup"]:3d}  short {s["short"]:3d}  base in fit {s["base_in_fit_any"]:3d}  '
              f'base-disjoint {s["base_disjoint"]:3d}  no fit article {s["no_fit_article_at_all"]:3d}  '
              f'fit articles/stream {s["mean_articles_in_fit"]:.2f} of {s["mean_articles"]:.1f}')
    if tr_in_pool:
        raise SystemExit('[overlap] the in-run prior fit articles are in the pool')
    print('wrote', fn, hashlib.sha1(open(fn, 'rb').read()).hexdigest())


if __name__ == '__main__':
    main()
