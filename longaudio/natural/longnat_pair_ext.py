#!/usr/bin/env python3
"""LongNat-ext vs LongNat, paired on the same questions (PREREG Addendum 3: descriptive, no claim).

LongNat-ext holds 27 LongNat stories with the same questions (same qids), in audio that runs on past the
article end to 45-60 min; its first part is the LongNat recording sample for sample. For each model, arm and
point this writes Δ = acc(ext) - acc(main) on the questions `ok` in both runs, with the story-clustered paired
bootstrap of longnat_table.py (10,000 resamples, seed 0, 95% percentile interval) and McNemar b/c (descriptive).
It also writes, per arm, the change of the arm-minus-reference gap, (arm - ref)_ext - (arm - ref)_main, on the
questions where all four results are `ok` (same bootstrap), and the median end-to-end latency of both runs on
the time1 questions timed in both.

  python longaudio/natural/longnat_pair_ext.py \
      --ext_root  $RESULTS_DIR/longnat_ext  --ext_data  $AA_DATA_ROOT/longnat_ext \
      --main_root $RESULTS_DIR/longnat      --main_data $AA_DATA_ROOT/longnat \
      --out       $RESULTS_DIR/longnat_ext
Writes <out>/PAIRED_EXT_MAIN.md and <out>/paired_ext_main.json. Status is PARTIAL while any paired result of
either run is missing, accuracy or timing (the timing count was added 2026-09-23 18:46 CDT; before, a run
whose accuracy was complete but whose timing was not yet run printed COMPLETE).
"""
import os, sys, json, argparse, datetime
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import longnat_table as T  # frozen collector: loaders, subsets, outcome(), boot_delta(), mcnemar()

REF = {'qwen3': 'full', 'qwen2_5': 'trunc'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ext_root', required=True)
    ap.add_argument('--ext_data', required=True)
    ap.add_argument('--main_root', required=True)
    ap.add_argument('--main_data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--archs', default='qwen3,qwen2_5')
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    ext, einfo = T.load_manifest(a.ext_data)
    mst, minfo = T.load_manifest(a.main_data)
    efp = {s['story_id']: T.story_fp(s) for s in ext}
    mfp = {s['story_id']: T.story_fp(s) for s in mst}
    msha = T.sha256_file(os.path.join(a.main_data, 'manifest.json'))
    esha = T.sha256_file(os.path.join(a.ext_data, 'manifest.json'))
    base_ok = einfo.get('base_manifest_sha256') == msha
    # the pairing: same story id, and every question identical (qid, text, options, answer, hard flag)
    by_m = {s['story_id']: s for s in mst}
    qkey = lambda q: (q['qid'], q['question'], list(q['options']), int(q['answer_idx']), bool(q.get('hard', False)))
    same_q, diff_q = 0, []
    for s in ext:
        m = by_m.get(s['story_id'])
        mq = {q['qid']: qkey(q) for q in (m['questions'] if m else [])}
        for q in s['questions']:
            if mq.get(q['qid']) == qkey(q):
                same_q += 1
            else:
                diff_q.append(q['qid'])
    first_part = Counter(bool(s.get('verification', {}).get('first_part_identical_to_main_set')) for s in ext)
    L, J = [], {'generated': datetime.datetime.now().isoformat(), 'boot': a.boot, 'seed': a.seed,
                'ext_manifest_sha256': esha, 'main_manifest_sha256': msha, 'base_matches': base_ok,
                'questions_identical': same_q, 'questions_differing': diff_q, 'models': {}}
    missing_total = 0
    missing_time_total = 0
    for arch in a.archs.split(','):
        rule = 'all'
        if arch == 'qwen3':
            rs = {r: open(os.path.join(r, 'Q30_SUBSET')).read().strip() for r in (a.ext_root, a.main_root)}
            rule = rs[a.ext_root]
            if rs[a.main_root] != rule:
                raise SystemExit(f'Q30 subsets differ: {rs}')
        want = [(s['story_id'], q['qid']) for s in ext for q in T.q_subset(s['questions'], rule)
                if q['qid'] not in diff_q]
        qe, _, ne = T.load_acc(a.ext_root, arch, T.ACC_TAGS[arch], efp)
        qm, _, nm = T.load_acc(a.main_root, arch, T.ACC_TAGS[arch], mfp)
        arms = lambda qd, k: qd.get(k, {'arms': {}})['arms']
        ref = REF[arch]
        R = {'q_rule': rule, 'n_want': len(want), 'n_stories': len({k[0] for k in want}), 'rows': {},
             'notes_ext': dict(ne), 'notes_main': dict(nm)}
        L.append(f"\n## {T.MODEL[arch]} (subset `{rule}`: {len(want)} questions in {R['n_stories']} stories)\n")
        L.append(f"Gap column: (arm - {ref})_ext - (arm - {ref})_main, on the questions where all four results are `ok`.\n")
        L.append(f"| arm | point | acc ext | acc main | Δ ext - main [95% CI] | b/c (p) | n | not ok ext | not ok main | "
                 f"gap change vs {ref} [95% CI] | n gap |")
        L.append('|---|---|---|---|---|---|---|---|---|---|---|')
        for (arm, p) in T.acc_rows():
            kk = T.key(arm, p)
            pr, se, sm = [], Counter(), Counter()
            gp = []
            for k in want:
                s1, c1, _ = T.outcome(arms(qe, k), kk)
                s2, c2, _ = T.outcome(arms(qm, k), kk)
                se[s1] += 1
                sm[s2] += 1
                if s1 == 'ok' and s2 == 'ok':
                    pr.append((k[0], c1, c2))
                    if kk != ref:
                        s3, r1, _ = T.outcome(arms(qe, k), ref)
                        s4, r2, _ = T.outcome(arms(qm, k), ref)
                        if s3 == 'ok' and s4 == 'ok':
                            gp.append((k[0], c1 - r1, c2 - r2))
            d = T.boot_delta(pr, a.boot, a.seed)
            mc = T.mcnemar(pr) if pr else None
            g = T.boot_delta(gp, a.boot, a.seed) if gp else None
            # a paired result is missing when one run has not produced it yet (not an infeasible status)
            miss = se.get('missing', 0) + sm.get('missing', 0)
            missing_total += miss
            row = {'status_ext': dict(se), 'status_main': dict(sm), 'delta': d, 'mcnemar': mc, 'gap_change': g,
                   'acc_ext': (sum(x[1] for x in pr) / len(pr)) if pr else None,
                   'acc_main': (sum(x[2] for x in pr) / len(pr)) if pr else None, 'n_pairs': len(pr)}
            R['rows'][kk] = row
            no = lambda c: ', '.join(f'{k} {v}' for k, v in sorted(c.items()) if k != 'ok' and v) or '0'
            bc = f"{mc['b']}/{mc['c']} ({mc['p']:.2g})" if mc else '-'
            n = f"({d['n_stories']}, {d['n_q']})" if d else '-'
            L.append(f"| {T.NAMES[arm]} | {p or '-'} | {T.f3(row['acc_ext'])} | {T.f3(row['acc_main'])} | {T.fd(d)} | {bc} | "
                     f"{n} | {no(se)} | {no(sm)} | {'ref' if kk == ref else T.fd(g)} | "
                     f"{(str(g['n_stories']) + ', ' + str(g['n_q'])) if g else '-'} |")
        # latency, descriptive: medians on the time1 questions timed in both runs
        twant = {(s['story_id'], q['qid']) for s in ext for q in T.q_subset(s['questions'], 'time1')}
        te, _ = T.load_time(a.ext_root, arch, 'main', efp, twant)
        tm, _ = T.load_time(a.main_root, arch, 'main', mfp, twant)
        tarms = [('noaudio', None), ('full', None), ('trunc', None), ('vote', None)] + \
                [(x, p) for p in ('cons', 'aggr') for x in ['fastv'] + T.PRE + T.S2]
        L.append(f"\nEnd-to-end latency, median s on the `time1` questions timed in both runs (descriptive):\n")
        L.append('| arm | point | n | ext | main | ext / main |')
        L.append('|---|---|---|---|---|---|')
        R['latency'] = {}
        for (arm, p) in tarms:
            kk = T.key(arm, p)
            both = []
            for (sid, qid) in sorted(twant):
                s1, v1 = T.time_outcome(te, sid, qid, kk)
                s2, v2 = T.time_outcome(tm, sid, qid, kk)
                # a timing result not run yet in either run keeps the status PARTIAL (counted like accuracy)
                missing_time_total += (s1 == 'missing') + (s2 == 'missing')
                if s1 == 'ok' and s2 == 'ok':
                    both.append((v1['total_s'], v2['total_s']))
            if not both:
                continue
            me, mm = T.median([x[0] for x in both]), T.median([x[1] for x in both])
            R['latency'][kk] = {'n': len(both), 'ext_s': me, 'main_s': mm}
            L.append(f"| {T.NAMES[arm]} | {p or '-'} | {len(both)} | {T.fs(me)} | {T.fs(mm)} | {me / mm:.2f}x |")
        if not R['latency']:
            L.append('(no question timed in both runs yet)')
        for k, v in sorted(ne.items()):
            L.append(f'- note (ext): {k}: {v}')
        for k, v in sorted(nm.items()):
            L.append(f'- note (main): {k}: {v}')
        J['models'][arch] = R
    status = ('COMPLETE' if not (missing_total or missing_time_total) else
              f'PARTIAL: {missing_total} accuracy and {missing_time_total} timing results are not run yet in one of the '
              f'two runs; every Δ and latency median uses paired questions only')
    J['status'] = status
    J['missing_acc'], J['missing_time'] = missing_total, missing_time_total
    head = ['# LongNat-ext vs LongNat on the same questions (PREREG Addendum 3: descriptive)', '',
            f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by `code/longnat_pair_ext.py` (bootstrap {a.boot} "
            f"resamples, seed {a.seed}). **Status: {status}**", '',
            f"- Ext: `{a.ext_data}/manifest.json` sha256 {esha[:16]}..., {len(ext)} stories; base manifest sha256 "
            f"{'matches' if base_ok else '**DOES NOT MATCH**'} the main manifest ({msha[:16]}...).",
            f"- Questions identical to the main set (qid, text, options, answer, hard): {same_q}; differing: {len(diff_q)}"
            + (f' {diff_q[:10]} (excluded)' if diff_q else '') + '.',
            f"- First part sample-identical to the LongNat audio (manifest verification): {first_part.get(True, 0)} of {len(ext)} stories.",
            '- Δ is ext minus main per question, story-clustered paired bootstrap, 95% percentile interval; b = right in '
            'ext only, c = right in main only (exact two-sided p, not clustered).',
            '- The ext audio adds 12-32 min of continuation narration after the article, which no question asks about. '
            'The README caveat applies: later story events can pull a whole-recording model toward a different answer.']
    txt = '\n'.join(head + L) + '\n'
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, 'PAIRED_EXT_MAIN.md'), 'w').write(txt)
    json.dump(J, open(os.path.join(a.out, 'paired_ext_main.json'), 'w'), indent=1, default=float)
    print(txt)


if __name__ == '__main__':
    main()
