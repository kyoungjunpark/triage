"""Q21 RERUN-A needle pre-check, part 2 (CPU only, NOT a result): which variant of the Aug-11 harness reproduces the printed
35/40/45-min fingerprints that backup/code_0818 (Aug 12 17:25) misses by a fraction of a token per item.
Imports the stream/token helpers from precheck_pool.py."""
import sys, os, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import precheck_pool as P

STEP = 300 * 16000
items = P.load_race(10 ** 6)
L = {it['audio_path']: P.n16(it['audio_path']) for it in items}
PR = {1800: (45000, 30.0, 44996.37), 2100: (52500, 35.0, 52427.44), 2400: (60000, 39.95, 59854.65), 2700: (67500, 44.88, 67162.2)}
PR40 = {2100: (52500, 35.0, 52403.775)}


def streams(n_train, n_items, dur, need_add, mod_kind, f_off, gap_s=0.0):
    pool = items[n_train:]
    need = int(np.ceil(dur / 150.0)) + need_add
    out = []
    for qi in range(n_items):
        modv = {'pool-need': len(pool) - need, 'pool': len(pool), 'pool-need-1': len(pool) - need - 1}[mod_kind]
        base = pool[(qi * 7) % max(1, modv)]
        fillers = [pool[(qi * 7 + f_off + j) % len(pool)] for j in range(need)]
        stream = []; placed = False
        for f in fillers:
            if not placed and sum(stream) >= 0.5 * dur * 16000:
                stream.append(L[base['audio_path']]); placed = True
            stream.append(L[f['audio_path']])
            if sum(stream) + gap_s * 16000 * (len(stream) - 1) >= dur * 16000:
                break
        if not placed:
            stream.insert(len(stream) // 2, L[base['audio_path']])
        tot = sum(stream) + int(gap_s * 16000) * (len(stream) - 1)
        out.append(P.tok_chunked(min(tot, int(dur * 16000)), STEP))
    return out


def vote(Ns, dur, wkind):
    nf, nt = [], []
    for N in Ns:
        W = {'item': max(1, int(round(N / dur * 60))), '1500': 1500, 'first': max(1, int(round(Ns[0] / dur * 60)))}[wkind]
        wl = [min(W, N - w0) for w0 in range(0, N, W)]
        nf.append(sum(1 for w in wl if w >= 64)); nt.append(sum(w for w in wl if w >= 64))
    return Ns[0], round(float(np.mean(nf)), 6), round(float(np.mean(nt)), 6)


base = dict(n_train=40, need_add=1, mod_kind='pool-need', f_off=1)
print('diagnostics, backup selection:')
for dur in (1800, 2100, 2400, 2700):
    Ns = streams(40, 100, dur, 1, 'pool-need', 1)
    full = int(round(1500 * dur / 60))
    short = [(qi, N) for qi, N in enumerate(Ns) if N < full]
    print(f'  {dur/60:.0f} min: short items {len(short)}, total deficit {sum(full - N for _, N in short)}, first 8 short {short[:8]}')
hits = []
for n_train, need_add, mod_kind, f_off, wkind, gap in itertools.product((30, 35, 38, 39, 40, 41, 42, 45, 50), (1, 2), ('pool-need', 'pool', 'pool-need-1'),
                                                                       (0, 1, 2), ('item', '1500', 'first'), (0.0,)):
    ok = True; res = {}
    for dur, pr in PR.items():
        r = vote(streams(n_train, 100, dur, need_add, mod_kind, f_off, gap), dur, wkind)
        res[dur] = r
        if not all(abs(x - y) <= 1e-6 * max(1, abs(y)) for x, y in zip(r, pr)):
            ok = False
            break
    if ok:
        hits.append((n_train, need_add, mod_kind, f_off, wkind, gap)); print('HIT', hits[-1], res)
print('hits:', hits)
