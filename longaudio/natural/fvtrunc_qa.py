#!/usr/bin/env python
"""FastV given the part that fits (PREREG Addendum 10), on the frozen LongNat harness.

Imports longnat_qa.py from this folder unmodified (md5 checked) and wraps run_question_acc: the harness's own `fastv` arm
runs on the first M = min(N, MAXPOS - P_max) audio tokens (the `trunc` window) with a copy of the story budget
whose full_ok is set, so K stays the point's budget from the full N. Records are renamed fastv@p -> fvtrunc@p
and carry M, N and `truncated`. Also registers Addendum 9's xaggr point. The file on disk is never edited.

  python longaudio/natural/fvtrunc_qa.py --mode acc --arch qwen2_5 --tag fvtrunc --arms fastv \
      --points cons,aggr,xaggr --q_subset all --batch_tokens 0 --data_root data/longnat \
      --out_root results/fvtrunc/longnat --prior_npy results/longnat/priors/universal_prior_qwen2_5_audio.npy
"""
import os, sys, copy, json, hashlib, datetime

CODE = os.environ.get('FVTRUNC_CODE') or os.path.dirname(os.path.abspath(__file__))
FROZEN = '0015cb0d861d18c4ec3c1b7bd495d1b0'   # longnat_qa.py as released; the copy that ran was 064e85102ab7c52df5649acbc66206d8
XAGGR = {'qwen3': (0.37, 0.20), 'qwen2_5': (0.29, 0.20)}   # Addendum 9


def main():
    path = os.path.join(CODE, 'longnat_qa.py')
    got = hashlib.md5(open(path, 'rb').read()).hexdigest()
    if got != FROZEN:
        raise SystemExit(f'{path} md5 {got} != frozen {FROZEN}')
    if '--arms' not in sys.argv or sys.argv[sys.argv.index('--arms') + 1] != 'fastv':
        raise SystemExit('run with --arms fastv (it is recorded as fvtrunc)')
    sys.path.insert(0, CODE)
    import longnat_qa as L
    for arch, pt in XAGGR.items():
        L.POINTS[arch]['xaggr'] = pt
    orig_q = L.run_question_acc

    def run_question_acc(H, R, a, st, q, pids, eN, sc, energy, B, arms, points):
        N = int(eN.shape[0])
        M = int(min(N, B['M_trunc']))
        Bv = copy.deepcopy(B)
        Bv['full_ok'] = True
        rec = orig_q(H, R, a, st, q, pids, eN[:M], sc[:M], None, Bv, {'fastv'}, points)
        extra = {'M': M, 'N': N, 'truncated': bool(M < N)}
        rec['arms'] = {(k.replace('fastv@', 'fvtrunc@', 1) if k.startswith('fastv@') else k): dict(v, **extra)
                       for k, v in rec['arms'].items()}
        rec['N'] = N
        rec['fvtrunc'] = extra
        return rec

    L.run_question_acc = run_question_acc
    me = os.path.abspath(__file__)
    prov = {'addendum': 10, 'harness': path, 'harness_md5': FROZEN, 'xaggr': XAGGR, 'wrapper': me,
            'wrapper_md5': hashlib.md5(open(me, 'rb').read()).hexdigest(), 'argv': sys.argv[1:],
            't': datetime.datetime.now().isoformat(timespec='seconds')}
    orig_meta = L.run_meta

    def run_meta(H, a, info, extra=None):
        d = orig_meta(H, a, info, extra)
        d['fvtrunc'] = prov
        return d

    L.run_meta = run_meta
    if '--out_root' in sys.argv:
        out_root = sys.argv[sys.argv.index('--out_root') + 1]
        os.makedirs(out_root, exist_ok=True)
        with open(os.path.join(out_root, f'FVTRUNC_PROVENANCE_{os.getpid()}.json'), 'w') as f:
            json.dump(prov, f, indent=1)
    print(f'[fvtrunc] fastv runs on the first min(N, MAXPOS-P_max) tokens; POINTS {L.POINTS}', flush=True)
    L.main()


if __name__ == '__main__':
    main()
