#!/usr/bin/env python
"""Tables for PREREG Addendum 5 (LongNat deployment timing). Reads the throughput run and, for the
sanity comparison, the section-7 batch-1 cold records of host A. Prints markdown.

  python longaudio/natural/longnat_throughput_table.py --root $RESULTS_DIR/longnat_throughput [--tag main]
"""
import os, sys, json, glob, argparse, statistics as S
from collections import defaultdict

REF = {'qwen3': 'full', 'qwen2_5': 'trunc'}
ARMS = {'qwen3': ['noaudio', 'full', 's2prec@cons', 's2prec@aggr', 's1@cons', 's1@aggr', 'dart@aggr', 'fastv@aggr'],
        'qwen2_5': ['noaudio', 'trunc', 's2prec@cons', 's2prec@aggr', 's1@cons', 's1@aggr', 'dart@aggr', 'fastv@aggr']}


def rd(p):
    out = []
    if os.path.exists(p):
        for l in open(p):
            try:
                out.append(json.loads(l))
            except Exception:
                pass
    return out


def med(x):
    x = [v for v in x if v is not None]
    return S.median(x) if x else None


def f(x, d=3):
    return '-' if x is None else f'{x:.{d}f}'


def sp(ref, v):
    return None if (ref is None or v is None or v == 0) else ref / v


def old_records(repo, arch):
    recs = {}
    for p in glob.glob(os.path.join(repo, 'results', 'longnat', arch, 'time_main', 'stories', '*.jsonl')):
        for r in rd(p):
            if r.get('type') == 'tq' and r.get('status') == 'ok':
                recs[(r['story_id'], r['qid'], r['arm'])] = r
    return recs


def byarm(recs):
    d = defaultdict(dict)
    for r in recs:
        if r.get('status') == 'ok':
            d[r['arm']][r['story_id']] = r
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'longnat_throughput'))
    ap.add_argument('--repo', default=os.environ.get('AA_ROOT', '.'))   # reads <repo>/results/longnat
    ap.add_argument('--tag', default='main')
    a = ap.parse_args()
    summary = {}
    for arch in ('qwen3', 'qwen2_5'):
        d = os.path.join(a.root, arch, a.tag)
        if not os.path.isdir(d):
            continue
        arms, ref = ARMS[arch], REF[arch]
        print(f'\n## {arch} ({"30B" if arch == "qwen3" else "3B"}), reference {ref}\n')
        san, t1 = rd(os.path.join(d, 'sanity.jsonl')), rd(os.path.join(d, 't1.jsonl'))
        t1enc, t2b = rd(os.path.join(d, 't1enc.jsonl')), rd(os.path.join(d, 't2b.jsonl'))
        t3, mb = rd(os.path.join(d, 't3.jsonl')), rd(os.path.join(d, 'maxb.jsonl'))
        S0, T1 = byarm(san), byarm(t1)
        stat = defaultdict(lambda: defaultdict(int))
        for r in san + t1 + t2b:
            stat[r.get('type')][(r['arm'], r.get('status'))] += 1
        old = old_records(a.repo, arch)
        sm = {}

        # ---- sanity + T1 + T2a
        print('| arm | n | 17966 cold s/q | 40367 cold s/q | ratio | T1 s/q | T1 enc s | T2a(harness enc) s/q | T2a(T1 enc) s/q | '
              'x ref cold | x ref T1 | x ref T2a(harness) | x ref T2a(T1) | letters T1=cold |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        rows = {}
        for arm in arms:
            s_ = S0.get(arm, {})
            t_ = T1.get(arm, {})
            o = [old[(r['story_id'], r['qid'], arm)]['total_s'] for r in s_.values()
                 if (r['story_id'], r['qid'], arm) in old]
            t2a = [r['prompt_s'] + (r['encoder_s'] + r['select_s']) / r['n_q'] + r['prefill_s'] for r in t_.values()]
            t2ac = [r['prompt_s'] + (r['encoder_s'] + r['select_s']) / r['n_q'] + r['prefill_s'] for r in s_.values()]
            same = sum(1 for k, r in t_.items() if k in s_ and r['pred'] == s_[k]['pred'])
            both = sum(1 for k in t_ if k in s_)
            rows[arm] = dict(n=len(s_), old=med(o), cold=med([r['total_s'] for r in s_.values()]),
                             t1=med([r['total_s'] for r in t_.values()]),
                             t1enc=med([r['encoder_s'] for r in t_.values()]), t2a=med(t2a), t2ac=med(t2ac),
                             same=f'{same}/{both}')
        for arm in arms:
            r, R = rows[arm], rows[ref]
            ratio = sp(r['cold'], r['old'])
            print(f"| {arm} | {r['n']} | {f(r['old'])} | {f(r['cold'])} | {f(ratio, 2)} | {f(r['t1'])} | "
                  f"{f(r['t1enc'])} | {f(r['t2ac'])} | {f(r['t2a'])} | {f(sp(R['cold'], r['cold']), 2)} | {f(sp(R['t1'], r['t1']), 2)} | "
                  f"{f(sp(R['t2ac'], r['t2ac']), 2)} | {f(sp(R['t2a'], r['t2a']), 2)} | {r['same']} |")
        sm['cold_t1_t2a'] = rows
        flag = [arm for arm, r in rows.items() if r['old'] and r['cold'] and abs(r['cold'] / r['old'] - 1) > 0.10]
        print(f'\nsanity: arms off the batch-1 reference medians by >10%: {flag or "none"}')
        for typ in ('sanity', 't1', 't2b'):
            nonok = {k: v for k, v in stat[typ].items() if k[1] != 'ok'}
            if nonok:
                print(f'{typ} non-ok records: {dict(nonok)}')

        # ---- encoder configs
        if t1enc:
            print('\n| encoder config | n | enc s | fe s | tower s | max abs diff | mean abs diff | min cos | peak GB |')
            print('|---|---|---|---|---|---|---|---|---|')
            ec = defaultdict(list)
            for r in t1enc:
                ec[r['cfg']].append(r)
            sm['t1enc'] = {}
            for c, rs in ec.items():
                row = dict(n=len(rs), enc=med([r['encoder_s'] for r in rs]), fe=med([r['fe_s'] for r in rs]),
                           tower=med([r['tower_s'] for r in rs]),
                           maxd=max((r['max_abs_diff'] or 0) for r in rs), meand=med([r['mean_abs_diff'] for r in rs]),
                           cos=min((r['cos_min'] if r['cos_min'] is not None else 1) for r in rs),
                           peak=max(r['peak_mem_gb'] for r in rs), shape_ok=all(r['shape_ok'] for r in rs))
                sm['t1enc'][c] = row
                print(f"| {c} | {row['n']} | {f(row['enc'])} | {f(row['fe'])} | {f(row['tower'])} | {row['maxd']:.4g} | "
                      f"{f(row['meand'], 5)} | {f(row['cos'], 5)} | {f(row['peak'], 1)} |")

        # ---- T2b
        if t2b:
            cm = {c: med([r['encoder_s'] for r in t1enc if r['cfg'] == c]) for c in {r['cfg'] for r in t1enc}}
            best = min(cm, key=cm.get)       # the fastest encoder for this model, applied to every arm alike
            encs = {r['story_id']: r['encoder_s'] for r in t1enc if r['cfg'] == best}
            print(f'\nT2b amortises the encoder config with the lowest median time on this model: {best} ({cm[best]:.3f} s)')
            T2 = byarm(t2b)
            print('\n| arm | n | per-q s (T2b) | question pass s | build s | cached tok | KV GB | peak GB | x ref | letters =cold | pass1=pass2 |')
            print('|---|---|---|---|---|---|---|---|---|---|---|')
            rows2 = {}
            for arm in arms:
                if arm == 'noaudio':
                    v = [r['total_s'] for r in T1.get('noaudio', {}).values()]
                    rows2[arm] = dict(n=len(v), perq=med(v), qp=med(v), build=0, tok=None, kv=None, peak=None,
                                      same='-', p12='-')
                    continue
                rs = T2.get(arm, {})
                perq = []
                for sid, r in rs.items():
                    t1r = T1.get(arm, {}).get(sid)
                    if t1r is None or sid not in encs:
                        continue
                    perq.append(t1r['prompt_s'] + (encs[sid] + r['select_s'] + r['build_s']) / r['n_q'] + r['qpass_s'])
                same = sum(1 for k, r in rs.items() if k in S0.get(arm, {}) and r['pred'] == S0[arm][k]['pred'])
                both = sum(1 for k in rs if k in S0.get(arm, {}))
                rows2[arm] = dict(n=len(rs), perq=med(perq), qp=med([r['qpass_s'] for r in rs.values()]),
                                  build=med([r['build_s'] for r in rs.values()]),
                                  tok=med([r['cached_tok'] for r in rs.values()]),
                                  kv=med([r['kv_gb'] for r in rs.values()]),
                                  peak=max([r['peak_mem_gb'] for r in rs.values()] or [None]) if rs else None,
                                  same=f'{same}/{both}', p12=f"{sum(r['pass1_same_pred'] for r in rs.values())}/{len(rs)}")
            for arm in arms:
                r, R = rows2[arm], rows2[ref]
                print(f"| {arm} | {r['n']} | {f(r['perq'])} | {f(r['qp'])} | {f(r['build'])} | {f(r['tok'], 0)} | "
                      f"{f(r['kv'], 2)} | {f(r['peak'], 1)} | {f(sp(R['perq'], r['perq']), 2)} | {r['same']} | {r['p12']} |")
            sm['t2b'] = rows2
            print('\nT2b per question = prompt (T1) + (encoder [the config named above] + selection + build) / n_q + '
                  'question pass (for Stage 2 / FastV: question rows below L + fusion + replay). noaudio = its T1 cold time.')

        # ---- T3
        if t3:
            bat = [r for r in t3 if r['type'] == 't3_batch']
            ooms = [r for r in t3 if r['type'] == 't3_oom']
            Bs = sorted({r['B'] for r in bat})
            qps = defaultdict(dict)
            eq = defaultdict(lambda: [0, 0])
            peak = defaultdict(dict)
            for arm in arms:
                for B in Bs:
                    rs = [r for r in bat if r['arm'] == arm and r['B'] == B]
                    if not rs:
                        continue
                    n = sum(r['n'] for r in rs)
                    qps[arm][B] = (n / sum(r['wall_s'] for r in rs), n)
                    peak[arm][B] = max(r['peak_mem_gb'] for r in rs)
                    for r in rs:
                        for it in r['items']:
                            c = S0.get(arm, {}).get(it['story_id'])
                            if c:
                                eq[(arm, B)][1] += 1
                                eq[(arm, B)][0] += int(c['pred'] == it['pred'])
            nfeas = {arm: max([qps[arm][B][1] for B in qps[arm]] or [0]) for arm in arms}
            best = {}
            print('\nquestions/s (x reference at the same B) [n questions; peak GB]\n')
            print('| arm | ' + ' | '.join(f'B={B}' for B in Bs) + ' |')
            print('|---|' + '---|' * len(Bs))
            for arm in arms:
                cells = []
                for B in Bs:
                    if B not in qps[arm]:
                        o = [r for r in ooms if r['arm'] == arm and r['B'] == B]
                        cells.append('OOM' if o else '-')
                        continue
                    q, n = qps[arm][B]
                    rq, rn = qps[ref].get(B, (None, 0))
                    cmp_ok = rq and rn == n
                    cells.append(f"{q:.3f}{'' if n == nfeas[arm] else ' PARTIAL'} (x{f(sp(1 / rq, 1 / q) if cmp_ok else None, 2)}) [{n}; {peak[arm][B]:.0f}]")
                comp = [(qps[arm][B][0], B) for B in Bs if B in qps[arm] and qps[arm][B][1] == nfeas[arm]]
                best[arm] = max(comp) if comp else (None, None)
                print(f'| {arm} | ' + ' | '.join(cells) + ' |')
            print('\nPARTIAL = an OOM stopped the sweep inside that B (only the shortest recordings ran); x ref is printed only '
                  'when the reference ran the same questions at that B.')
            print('\n| arm | best complete B | questions/s | x ref at its own best complete B |')
            print('|---|---|---|---|')
            for arm in arms:
                q, B = best[arm]
                print(f"| {arm} | {B} | {f(q)} | {f(sp(1 / best[ref][0], 1 / q) if q and best[ref][0] else None, 2)} |")
            print('\nT3 letters equal to the batch-1 cold letters: ' +
                  ', '.join(f'{k[0]}@B{k[1]} {v[0]}/{v[1]}' for k, v in sorted(eq.items()) if v[0] != v[1]) or 'all equal')
            if all(v[0] == v[1] for v in eq.values()):
                print('(all equal)')
            print(f'T3 OOM records: {[(r["arm"], r["B"]) for r in ooms] or "none"}')
            sm['t3'] = {arm: {B: v for B, v in d_.items()} for arm, d_ in qps.items()}
        if mb:
            print('\n| arm | max B | first OOM | N | peak GB at max B |')
            print('|---|---|---|---|---|')
            sm['maxb'] = {}
            for r in [x for x in mb if x['type'] == 'maxb']:
                pk = [x['peak_mem_gb'] for x in mb if x['type'] == 'maxb_trial' and x['arm'] == r['arm'] and x['B'] == r['max_B'] and x['ok']]
                print(f"| {r['arm']} | {r['max_B']} | {r['first_fail']} | {r['N']} | {f(pk[0] if pk else None, 1)} |")
                sm['maxb'][r['arm']] = r
        summary[arch] = sm
    json.dump(summary, open(os.path.join(a.root, f'summary_{a.tag}.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
