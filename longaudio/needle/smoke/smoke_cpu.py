"""CPU-only smoke test of the needle code paths (NOT a result): needle_q21 selftest -> cal -> needle_pick -> long -> multi ->
needle_agg, on audio cropped to 8 s per article, the model in fp32 on CPU, a tiny grid and 1 item per cell, CUDA hidden.
Pass 1 (output /tmp/nd_smoke, maxpos 800) runs the ordinary paths. With 8-s articles the longest stream is 600 tokens, so
everything fits there: pass 1 does NOT reach the context-overflow or shortlist-clamp paths.
Pass 2, the clamp pass (output /tmp/nd_smoke_clamp), reuses pass 1's selftest and cal and runs long and multi at maxpos 380 with
hand-set transfer picks (.85/.45 and .85/.55, not the rule's picks), so that full audio overflows, the shortlist is clamped to the
budget, and a keep larger than the budget fails as a context overflow, in the two-stage arm and in a fixed arm. clamp_check then
asserts, record by record, the width and clamp arithmetic and the context outcome, that every one of those paths ran, and that
needle_agg's tallies equal the records' (a context failure is not a clamp and not a 'no shortlist' case).
Usage: CUDA_VISIBLE_DEVICES= python smoke_cpu.py selftest|cal|pick|long|multi|agg|clamp_setup|clamp_long|clamp_multi|clamp_agg|clamp_check
"""
import os, sys, json, shutil
assert os.environ.get('CUDA_VISIBLE_DEVICES', 'x') == '', 'hide the GPUs'
CODE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'code')
sys.path.insert(0, CODE)
OUT = '/tmp/nd_smoke'
OUT2 = '/tmp/nd_smoke_clamp'
PRIOR = os.path.join(OUT, 'universal_prior_qwen2_5_audio.npy')   # the name the harness checks
os.makedirs(OUT, exist_ok=True)
if not os.path.exists(PRIOR):
    shutil.copyfile(os.path.join(os.environ.get('AA_ROOT', '.'), 'priors', 'qwen2_5_omni_3b.npy'), PRIOR)
PSHA1 = 'cb521736b7cbadf8e89b9ac5c913d1eab56d4f19'
SMOKE_CFG = {"R1": [0.5, 1.0], "R2": [0.25, 0.45], "cal_durs": [12.0, 20.0], "cal_n": 1, "long_durs": [20.0, 40.0], "long_pos": [0.5],
             "long_n": 1, "selx_durs": [40.0], "selx_n": 1, "multi_ks": [1, 2], "multi_n": 1, "multi_dur": 20.0, "n_fit": 2,
             "st_sec": 8.0, "st_tok": 200, "maxpos": 800, "w_nominal": 250}
CLAMP_MAXPOS = 380
CLAMP_CFG = dict(SMOKE_CFG, maxpos=CLAMP_MAXPOS)
CLAMP_PICKS = {'conservative': {'r1': 0.85, 'r2': 0.45}, 'aggressive': {'r1': 0.85, 'r2': 0.55}}
TRANSFER = '20'
L_PREFIX, NL_LAYERS = 2, 36
phase = sys.argv[1]


def run_driver(mode, out, cfg):
    import soundfile as sf
    _read = sf.read

    def read_crop(path, *a, **k):
        wav, sr = _read(path, *a, **k)
        return wav[: int(8 * sr)], sr

    sf.read = read_crop
    import torch
    torch.set_num_threads(int(os.environ.get('SMOKE_THREADS', '8')))
    import model_loader
    _lt = model_loader.load_thinker

    def lt(model_id, arch, device, attn='eager'):
        proc, th, tok = _lt(model_id, arch, 'cpu', attn=attn)
        th.float()
        return proc, th, tok

    import needle_q21 as M
    M.load_thinker = lt
    argv = ['needle_q21', '--mode', mode, '--model_id', os.environ['AA_M3B'], '--arch', 'qwen2_5', '--device', 'cpu',
            '--prior_npy', PRIOR, '--prior_sha1', PSHA1, '--outdir', out, '--smoke', '--smoke_cfg', json.dumps(cfg)]
    if mode in ('long', 'multi'):
        argv += ['--picks', f'{out}/picks.json']
    sys.argv = argv
    M.main()
    n = len([f for f in os.listdir(f'{out}/{mode}/items') if f.endswith('.json')])
    print(f'[smoke] {out} {mode}: {n} records')


def check_records(out, maxpos):
    """Record-level assertions on one pass's long and multi records: the width and clamp arithmetic of every two-stage
    question, the context rule of every question, and which paths ran."""
    import glob
    CLAMP_MAXPOS = maxpos   # the budget of the pass being checked
    recs = [json.load(open(f)) for m in ('long', 'multi') for f in sorted(glob.glob(f'{out}/{m}/items/*.json'))]
    assert recs, f'no records under {out}'
    seen = {'fixed_ctx': 0, 'fixed_ran': 0, 'dep_clamped_ran': 0, 'dep_ctx': 0, 'dep_unclamped_ran': 0, 'full_ctx_items': 0}
    for r in recs:
        N, key = int(r['N']), r['key']
        room = CLAMP_MAXPOS - max(r['prompt_len']) - 8
        for nm, a in r['arms'].items():
            if nm.startswith('vote'):
                continue
            for q in a.get('q', []):
                S = q['S']
                if q['err'] is not None:
                    assert q['err'] == 'context' and S > CLAMP_MAXPOS and q['v'] is None and not q['ok'], (key, nm, q)
                else:
                    assert S <= CLAMP_MAXPOS and q['v'] is not None, (key, nm, S)
                if nm.startswith('dep_'):
                    r1, r2 = a['r1'], a['r2']
                    K = max(1, int(N * r2)); mK0 = min(N, max(K, int(round(N * r1)))); mK = max(K, min(mK0, room))
                    assert (q['K'], q['mK_unclamped'], q['mK']) == (K, mK0, mK), (key, nm, q, (K, mK0, mK, room))
                    assert q['clamped'] == (mK < mK0), (key, nm, q)
                    if q['err'] is None:
                        assert q['S_keep'] == S - mK + K, (key, nm, q)
                        assert q['layer_tokens'] == L_PREFIX * S + (NL_LAYERS - L_PREFIX) * q['S_keep'], (key, nm, q)
                        seen['dep_clamped_ran' if q['clamped'] else 'dep_unclamped_ran'] += 1
                    else:
                        assert K > room, (key, nm, q, room)   # the only way a clamped prefix overflows
                        seen['dep_ctx'] += 1
                else:
                    seen['fixed_ctx' if q['err'] else 'fixed_ran'] += 1
            if a.get('q'):
                assert (a.get('err') == 'context') == any(q['err'] == 'context' for q in a['q']), (key, nm, a.get('err'))
        seen['full_ctx_items'] += int(r['arms']['full'].get('err') == 'context')
    print(f'[clamp_check] {out} (maxpos {maxpos}): {len(recs)} records, paths {seen}')
    return recs, seen


def clamp_check():
    """Pass 1 must run the unclamped two-stage path with no overflow; the clamp pass must run every overflow and clamp path;
    then needle_agg's tallies on the clamp pass must equal its records."""
    _, s1 = check_records(OUT, SMOKE_CFG['maxpos'])
    assert s1['dep_unclamped_ran'] > 0 and s1['dep_clamped_ran'] == 0 and s1['dep_ctx'] == 0 and s1['fixed_ctx'] == 0, s1
    recs, seen = check_records(OUT2, CLAMP_MAXPOS)
    for k in ('fixed_ctx', 'fixed_ran', 'dep_clamped_ran', 'dep_ctx', 'full_ctx_items'):
        assert seen[k] > 0, f'[clamp_check] path {k} never ran; the clamp pass does not test what it claims'
    # agg tallies against the records (tab:longaudio rows, old selection)
    ag = json.load(open(f'{OUT2}/agg.json'))
    rows = ag['tab_longaudio']['rows']
    lng = [r for r in recs if r['key'].startswith('long_old')]
    for nm in ('dep_cons', 'dep_aggr'):
        for d in sorted({float(r['dur']) for r in lng}):
            rs = [r for r in lng if float(r['dur']) == d]
            q0 = [r['arms'][nm]['q'][0] for r in rs]
            want = {'ctx_dep': sum(q['err'] == 'context' for q in q0),
                    'clamped': sum(bool(q['clamped']) and q['err'] is None for q in q0),
                    'no_shortlist': sum(q['mK'] == q['K'] and q['err'] is None for q in q0)}
            got = {f: rows[nm][f][str(d)] for f in want}
            assert got == want, (nm, d, got, want)
            ctx_all = sum(r['arms'][nm].get('err') == 'context' for r in rs)
            assert rows[nm]['ctx'][str(d)] == ctx_all, (nm, d, rows[nm]['ctx'][str(d)], ctx_all)
    for nm in ('full', 'single'):
        for d in sorted({float(r['dur']) for r in lng}):
            rs = [r for r in lng if float(r['dur']) == d]
            assert rows[nm]['ctx'][str(d)] == sum(r['arms'][nm].get('err') == 'context' for r in rs), (nm, d)
    print('[clamp_check] agg tallies equal the records (context, clamped, no shortlist, per arm and duration)')
    print('[clamp_check] PASS')


if phase in ('selftest', 'cal', 'long', 'multi'):
    run_driver(phase, OUT, SMOKE_CFG)
elif phase == 'pick':
    import needle_pick as P
    sys.argv = ['needle_pick', '--cal_dir', f'{OUT}/cal', '--out', f'{OUT}/picks.json', '--transfer_dur', TRANSFER]
    P.main()
elif phase == 'agg':
    import needle_agg as A
    sys.argv = ['needle_agg', '--R', OUT, '--out', f'{OUT}/agg.json', '--no_overlap']
    A.main()
elif phase == 'clamp_setup':
    shutil.rmtree(OUT2, ignore_errors=True)
    os.makedirs(OUT2)
    for m in ('selftest', 'cal'):
        shutil.copytree(f'{OUT}/{m}', f'{OUT2}/{m}')
    pk = json.load(open(f'{OUT}/picks.json'))
    pk['transfer'] = dict(pk['transfer'], **CLAMP_PICKS)
    pk['CLAMP_SMOKE'] = f'transfer hand-set to {CLAMP_PICKS} (not the rule): the long and multi modes run at maxpos {CLAMP_MAXPOS}'
    json.dump(pk, open(f'{OUT2}/picks.json', 'w'), indent=1)
    print(f'[smoke] clamp_setup: {OUT2} with pass-1 selftest and cal, picks {CLAMP_PICKS}, maxpos {CLAMP_MAXPOS}')
elif phase in ('clamp_long', 'clamp_multi'):
    run_driver(phase[6:], OUT2, CLAMP_CFG)
elif phase == 'clamp_agg':
    import needle_agg as A
    sys.argv = ['needle_agg', '--R', OUT2, '--out', f'{OUT2}/agg.json', '--no_overlap']
    A.main()
elif phase == 'clamp_check':
    clamp_check()
else:
    raise SystemExit(f'unknown phase {phase}')
