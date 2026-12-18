"""Q21 RERUN-A needle pre-check (CPU only, no model weights). NOT a result: it decides whether the printed needle runs' item
selection can be reproduced from the RACE copy on this box, before any GPU run is designed around it.

Every printed long-audio file stores, per duration, the first item's measured token count (tokens_full) and the per-item means
of the voting arms' forwards and tokens. When a stream runs out of filler articles before the nominal duration, those numbers
depend on WHICH articles were drawn, i.e. on the RACE item list and the pool size the selection indexes into. This script
rebuilds every stream's length from the audio headers and the harness's own selection rules and prints the predicted
fingerprints next to the printed ones.

  old selection (backup/code_0818/longaudio_qa.py, md5 233a88da; the tab:longaudio / tab:multineedle files):
      bases   = pool[(qi*7 + 13m) % max(1, len(pool) - need)],  fillers = pool[(qi*7 + 1 + j) % len(pool)], j < need
  SEL selection (code/longaudio_qa.py, md5 563a9d2d; the needle_v2 calibration files):
      SEL = default_rng(12345).permutation(len(pool) - need_max), bases = pool[SEL[(qi*K + m) % len(SEL)]],
      fillers = pool[(qi*7 + 1 + j) % len(pool)] skipping the bases, qi = offset + i
Token counts: feature_attention_mask sum of the processor (checked here against the processor for several lengths), then
Qwen2_5OmniAudioEncoder._get_feat_extract_output_lengths; chunked encoding in extractor windows, windows under 16000 samples
dropped (encode()). Voting: W = max(1, round(N/dur*60)); windows under 64 tokens skipped (_vote()).
Usage: python precheck_pool.py [--no_proc]
"""
import os, sys, json, math, argparse
import numpy as np
import soundfile as sf

ROOT = os.environ.get('AA_DATA_ROOT', 'data')
AM = os.path.join(ROOT, 'audiomarathon', 'race_audio')
N_TRAIN = 40

# printed fingerprints (from the August result files and the needle_v2 calibration files, not included):
# dur_s -> (tokens_full, vote fwd_per_item, vote tok_per_item[, vote_triage tok, merge fwd, merge tok at keep])
# Aug-11 runs (every tab:longaudio file, 20-45 min, and the n=40 shards): an earlier harness than backup/code_0818 (Aug 12 17:25),
# whose tokens_full was assumed (1500 tok/min x D, cf. the backup's comment "measured, not assumed") and whose voting window was a fixed
# 1500 tokens ("W is a ONE-MINUTE window (1500 tok/min)"). Aug-13 runs (80 min, 5/10 min, multi-needle): backup/code_0818 itself,
# tokens_full measured on the first item and W = round(N/dur*60) per item.
PRINTED_AUG11_N100 = {1200: (30000, 20.0, 30000.0), 1500: (37500, 25.0, 37500.0), 1800: (45000, 30.0, 44996.37),
                      2100: (52500, 35.0, 52427.44), 2400: (60000, 39.95, 59854.65), 2700: (67500, 44.88, 67162.2)}
PRINTED_AUG11_N40 = {300: (7500, 5.0, 7500.0), 600: (15000, 10.0, 15000.0), 1200: (30000, 20.0, 30000.0),
                     1500: (37500, 25.0, 37500.0), 2100: (52500, 35.0, 52403.775)}
PRINTED_AUG13_N100 = {300: (7500, 5.0, 7500.0), 600: (15000, 10.0, 15000.0), 4800: (112059, 80.0, 117637.06)}
PRINTED_SEL = {  # offset -> dur -> (tokens_full, vote fwd, vote tok, {keep: (vote_triage tok, merge fwd, merge tok)})
    0: {600: (15000, 10.0, 15000.0), 1200: (30000, 20.0, 30000.0), 1800: (45000, 30.0, 45000.0),
        2700: (66622, 45.0, 67005.5, {0.1: (6692.933333333333, 5.0, 6700.6), 0.25: (16747.233333333334, 12.0, 16751.8)})},
    100: {600: (15000, 10.0, 15000.0), 1200: (30000, 20.0, 30000.0), 1800: (45000, 30.0, 45000.0),
          2700: (67500, 45.0, 67305.73333333334, {0.1: (6727.4, 5.0, 6730.6), 0.25: (16822.333333333332, 12.0, 16826.666666666668)})}}


def load_race(want):                      # longaudio_qa.load_race, verbatim logic
    b = json.load(open(os.path.join(AM, 'race_benchmark.json')))
    seen, items = set(), []
    for it in b:
        ap = it['audio_path']
        if ap in seen or not os.path.exists(os.path.join(AM, ap)):
            continue
        seen.add(ap)
        items.append(it)
        if len(items) >= want:
            break
    return items


def n16(ap):                              # length after read_wav's resampling rule
    inf = sf.info(os.path.join(AM, ap))
    return inf.frames if inf.samplerate == 16000 else int(inf.frames * 16000 / inf.samplerate)


def frames_of(n):                         # feature_attention_mask sum (verified against the processor below)
    return -(-n // 160)


def tok_window(n):
    a_ = (frames_of(n) - 1) // 2 + 1
    return (a_ - 2) // 2 + 1


def tok_chunked(n, step):
    t = 0
    for s0 in range(0, n, step):
        seg = min(step, n - s0)
        if seg < 16000:
            break
        t += tok_window(seg)
    return t


def build(L, pool, qi, dur, need, K, sel=None, pos=0.5):
    if sel is None:
        bases = [pool[(qi * 7 + 13 * m) % max(1, len(pool) - need)] for m in range(K)]
        fillers = [pool[(qi * 7 + 1 + j) % len(pool)] for j in range(need)]
    else:
        bases = [pool[int(sel[(qi * K + m) % len(sel)])] for m in range(K)]
        bp = {b['audio_path'] for b in bases}
        fillers, j = [], 0
        while len(fillers) < need:
            f = pool[(qi * 7 + 1 + j) % len(pool)]
            j += 1
            if f['audio_path'] not in bp:
                fillers.append(f)
    want_at = [pos] if K == 1 else [(m + 1) / (K + 1) for m in range(K)]
    stream, placed = [], 0
    for f in fillers:
        while placed < K and sum(stream) >= want_at[placed] * dur * 16000:
            stream.append(L[bases[placed]['audio_path']]); placed += 1
        stream.append(L[f['audio_path']])
        if sum(stream) >= dur * 16000:
            break
    while placed < K:
        stream.insert(len(stream) // 2 + placed, L[bases[placed]['audio_path']]); placed += 1
    dup = any(f['audio_path'] in {b['audio_path'] for b in bases} for f in fillers)
    return min(sum(stream), int(dur * 16000)), dup, [b['audio_path'] for b in bases]


def vote_stats(N, dur, keeps=(), W=None):
    W = W or max(1, int(round(N / dur * 60)))
    wl = [min(W, N - w0) for w0 in range(0, N, W)]
    nf = sum(1 for w in wl if w >= 64); nt = sum(w for w in wl if w >= 64)
    ex = {}
    for k in keeps:
        vt = [max(1, int(w * k)) for w in wl]
        vt_t = sum(x for x in vt if x >= 64)
        K_ = max(1, int(N * k))
        ml = [min(W, K_ - w0) for w0 in range(0, K_, W)]
        ex[k] = (vt_t, sum(1 for w in ml if w >= 64), sum(w for w in ml if w >= 64))
    return nf, nt, ex


def main():
    p = argparse.ArgumentParser(); p.add_argument('--no_proc', action='store_true'); a = p.parse_args()
    step = 300 * 16000
    if not a.no_proc:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(os.environ['AA_M3B'])
        fe = proc.feature_extractor
        print(f'extractor n_samples {fe.n_samples} hop {fe.hop_length} chunk_length {getattr(fe, "chunk_length", None)}')
        step = int(fe.n_samples)
        for n in (16000, 16001, 16159, 16160, 16161, 1234567, 4799999, 4800000):
            f = proc(text='x', audio=[np.zeros(n, np.float32)], sampling_rate=16000, return_tensors='pt')
            ms = int(f['feature_attention_mask'].sum())
            print(f'  n {n}: mask sum {ms} formula {frames_of(n)} {"OK" if ms == frames_of(n) else "MISMATCH"}; tokens {tok_window(n)}')
            if ms != frames_of(n):
                raise SystemExit('token formula does not match the processor')
    items = load_race(10 ** 6)
    L = {it['audio_path']: n16(it['audio_path']) for it in items}
    arts = list(L.values())
    print(f'RACE items (unique existing articles) {len(items)}; article length min/median/max '
          f'{min(arts)/16000:.1f}/{np.median(arts)/16000:.1f}/{max(arts)/16000:.1f} s; step {step}')
    # read_wav length check on 3 files (sf.read length vs header frames)
    for it in items[:3]:
        w, sr = sf.read(os.path.join(AM, it['audio_path']))
        print(f'  {it["audio_path"]}: sf.read {len(w)} sr {sr} header-based n16 {L[it["audio_path"]]}')
    ok_all = True

    def cmp(tag, dur, pred, printed, tol=1e-6):
        nonlocal ok_all
        good = all(abs(x - y) <= tol * max(1, abs(y)) for x, y in zip(pred, printed))
        ok_all &= good
        print(f'  {tag} {dur/60:5.1f} min: predicted {pred} printed {printed} {"MATCH" if good else "DIFFER"}')

    for tag, want_n, printed, aug11 in (('Aug-11 n100', 100, PRINTED_AUG11_N100, True), ('Aug-11 n40', 40, PRINTED_AUG11_N40, True),
                                        ('Aug-13 n100', 100, PRINTED_AUG13_N100, False)):
        its = load_race(N_TRAIN + want_n + 200); pool = its[N_TRAIN:]
        print(f'\nOLD selection, {tag}: load_race({N_TRAIN + want_n + 200}) -> {len(its)} items, pool {len(pool)}, '
              f'{"W 1500 fixed, tokens_full assumed 1500/min" if aug11 else "W per item, tokens_full measured"}')
        for dur, pr in sorted(printed.items()):
            need = int(np.ceil(dur / 150.0)) + 1
            Ns = [tok_chunked(build(L, pool, qi, dur, need, 1)[0], step) for qi in range(want_n)]
            vs = [vote_stats(N, dur, W=1500 if aug11 else None) for N in Ns]
            t0 = int(round(1500 * dur / 60)) if aug11 else Ns[0]
            pred = (t0, round(np.mean([v[0] for v in vs]), 6), round(np.mean([v[1] for v in vs]), 6))
            cmp('old', dur, pred, pr)
            short = [(qi, N) for qi, N in enumerate(Ns) if N < int(round(1500 * dur / 60))]
            if short:
                print(f'      short streams {len(short)}/{want_n}, first-item N {Ns[0]}')
    for k in (2, 3, 4, 8):                  # multi-needle streams at 20 min (all full length in print)
        its = load_race(N_TRAIN + 100 + 200); pool = its[N_TRAIN:]
        need = int(np.ceil(1200 / 150.0)) + 1
        Ns = [tok_chunked(build(L, pool, qi, 1200.0, need, k)[0], step) for qi in range(100)]
        cmp(f'old mn{k}', 1200.0, (Ns[0], round(float(np.mean(Ns)), 6)), (30000, 30000.0))
    its = load_race(N_TRAIN + 400); pool = its[N_TRAIN:]
    need_max = int(np.ceil(2700 / 150.0)) + 1
    sel = np.random.default_rng(12345).permutation(max(1, len(pool) - need_max))
    print(f'\nSEL selection: load_race({N_TRAIN + 400}) -> {len(its)} items, pool {len(pool)}, needle pool (len SEL) {len(sel)}')
    for off, rows in PRINTED_SEL.items():
        for dur, pr in sorted(rows.items()):
            need = int(np.ceil(dur / 150.0)) + 1
            Ns = [tok_chunked(build(L, pool, off + i, dur, need, 1, sel=sel)[0], step) for i in range(30)]
            vs = [vote_stats(N, dur, keeps=(0.1, 0.25)) for N in Ns]
            pred = (Ns[0], round(np.mean([v[0] for v in vs]), 6), round(np.mean([v[1] for v in vs]), 6))
            cmp(f'SEL off{off}', dur, pred, pr[:3])
            if len(pr) > 3:
                for kp, (vt, mf, mt) in pr[3].items():
                    pk = (round(np.mean([v[2][kp][0] for v in vs]), 6), round(np.mean([v[2][kp][1] for v in vs]), 6),
                          round(np.mean([v[2][kp][2] for v in vs]), 6))
                    cmp(f'SEL off{off} keep{kp} vote_triage/merge', dur, pk, (vt, mf, mt))
    print(f'\nALL FINGERPRINTS MATCH: {ok_all}')


if __name__ == '__main__':
    main()
