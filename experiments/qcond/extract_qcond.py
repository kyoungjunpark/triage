"""Question-conditioned Stage-1 predictor, step 1 of 3: extraction, GPU.

For every item of the complete MMSU, DREAM or RACE set (AA_FULLSET=1, so each item carries its
rb_key) this saves
  feats    the encoder output per audio token, the features the release prior reads
           (msweep_mcq.build_seq -> thinker.get_audio_features), once per distinct audio clip;
  targets  the attention each audio token receives in one full-audio forward pass with the
           item's own question, summed over all layers and heads, raw (train_qcond.py z-scores
           every target the same way), from these query rows:
             audio      the audio rows: the release prior's target, question-agnostic (causal)
             text       every row after the audio span (question, options, template tail): the
                        question-dependent target
             text_rn    text, each (layer, head, row) first normalised to sum 1 over the audio,
                        so rows that give the audio little attention count as much as the others
             text_L<L>  text over layers < L: what Stage 2 observes at its cut, here on all N
             last8      the last 8 rows (msweep_mcq.observed_g with g_last=8)
             last1      the last row, whose logits give the answer letter
  text     the question, the options and the exact prompt text that follows the audio.
Attention weights are read by forward hooks on each decoder layer's self_attn, as the overlay's
_rb_early does, and reduced there, so no [H, T, T] map outlives its layer. --selfcheck compares
the hooks with the harness's own target functions.

Run with the overlay first on PYTHONPATH (README.md):
    python extract_qcond.py --bench dream [--shard 0/2]
Writes <out_dir>/<bench>/partJJJJofPPPP.pt (items) + .feats.pt (features) and manifest.json;
finished parts are skipped on a re-run.
"""
from __future__ import annotations
import os, sys, gc, json, time, hashlib, argparse
import importlib.util as _ilu
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
REL = os.environ.get('AA_ROOT', REPO)
OVERLAY = os.environ.get('AA_OVERLAY', os.path.join(REPO, 'experiments', 'overlay'))
for _d in (os.path.join(REL, 'lib'), os.path.join(REL, 'analysis'), OVERLAY):
    if _d not in sys.path:
        sys.path.append(_d)

# The overlay's msweep_mcq (AA_FULLSET, rb_key) must win over lib/'s copy: pin it in
# sys.modules before anything imports it, as msweep_ablation_rb.py does at its top.
_spec = _ilu.spec_from_file_location('msweep_mcq', os.path.join(OVERLAY, 'msweep_mcq.py'))
M = _ilu.module_from_spec(_spec); sys.modules['msweep_mcq'] = M; _spec.loader.exec_module(M)
assert hasattr(M, '_rb_full'), 'overlay msweep_mcq not loaded'
from model_loader import load_thinker
from probe_learnability import spearman
import early_cut_validate as ECV

LOADERS = {'mmsu': M.load_mmsu, 'dream': M.load_dream, 'race': M.load_race}   # the prior's fitter's set
CLIPS_JSON = os.path.join(REL, 'priors', 'clips', 'qwen2_5_omni_3b.json')
OOM_RUN_ABORT = 20          # as msweep_ablation_rb.py: this many OOMs in a row = poisoned allocator


class HookError(RuntimeError):
    pass


def row_names(L):
    return ('audio', 'text', 'text_rn', f'text_L{L}', 'last8', 'last1')


def qtext(it):
    """The prompt text that follows the audio, exactly as build_seq writes it."""
    optstr = "\n".join(f"{M.LETTERS[i]}. {o}" for i, o in enumerate(it["opts"]))
    return f"{it['q']}\n{optstr}\nAnswer with the letter of the correct option."


def prior_fit_keys(bench, fit, items, data_root, clip_list):
    """rb_keys of the items the release prior was fit on: standard_split's fit set, which
    cross_type_universal_rb.py passes to the ridge (priors/clips/qwen2_5_omni_3b.json)."""
    if bench == 'race':
        # load_race's fit items carry no rb_key: match on audio hash, question and options.
        pool = {}
        for x in items:
            pool.setdefault((x['aid'], x['q'], tuple(x['opts'])), []).append(x['rb_key'])
        keys = []
        for x in fit:
            cand = pool.get((M._clip_id(x), x['q'], tuple(x['opts']))) or []
            if not cand:
                raise SystemExit(f'race: fit item not in the complete set: {x["q"][:70]!r}')
            keys.append(cand.pop(0))
    else:
        keys = [x['rb_key'] for x in fit]
    if len(set(keys)) != len(fit) or len(fit) != M.FIT_N[bench]:
        raise SystemExit(f'{bench}: fit set has {len(set(keys))} keys, FIT_N is {M.FIT_N[bench]}')
    keys = set(keys)
    if bench == 'dream' and keys != {f'dream:{j}' for j in range(M.FIT_N['dream'])}:
        raise SystemExit('dream: fit set is not the first FIT_N rows in parquet order')
    if bench == 'race':
        tag = {x['rb_key']: x for x in items}
        if not all(tag[k]['rb_fit_article'] for k in keys):
            raise SystemExit('race: a fit question lies outside the 100 reserved articles')
        n_art = len({k.split(':', 2)[2] for k in keys})          # rb_key = race:<q index>:<audio_path>
        return keys, f'{len(keys)} questions on {n_art} of the 100 reserved articles'
    if bench == 'mmsu':
        if not os.path.isfile(clip_list):
            return keys, f'id list {clip_list} not found, not checked'
        want = set(json.load(open(clip_list))['datasets']['mmsu']['ids'])
        import data_mmsu as DM
        col = DM.load_mmsu(local_dir=os.path.join(data_root, 'mmsu') if data_root else None)['id']
        got = {str(col[int(k.split(':', 1)[1])]) for k in keys}
        if got != want:
            raise SystemExit(f'mmsu: fit set differs from {clip_list} ({len(got - want)} ids not listed)')
        return keys, f'matches the {len(want)} ids of {os.path.basename(clip_list)}'
    return keys, 'first 400 rows (the clip file states this rule; it lists no ids)'


class RowSums:
    """Attention onto the audio span from several query-row sets, reduced inside each decoder
    layer's self_attn forward hook. Per layer as _row_targets (msweep_ablation_rb.py): bf16 sum
    over heads and rows, then float, accumulated in float64."""

    def __init__(self, layers, L):
        self.L, self.nl, self.on = L, len(layers), False
        self.handles = [lay.self_attn.register_forward_hook(self._hook(li))
                        for li, lay in enumerate(layers)]
        self.reset()

    def reset(self):
        """Drop every reference to GPU memory (an OOM handler must, before empty_cache)."""
        self.acc, self.mass, self.H, self.seen, self.missing = None, None, None, 0, False

    def arm(self, s, N, T, drop):
        self.reset()
        self.s, self.N, self.T, self.drop, self.on = s, N, T, drop, True

    def take(self):
        if self.seen != self.nl:
            raise HookError(f'{self.seen} of {self.nl} decoder layers reported attention')
        R = self.T - self.s - self.N
        out = {k: v.cpu().numpy() for k, v in self.acc.items()}
        full = self.nl * self.H * R              # every softmax row sums to 1
        chk = {'mass': abs(float(self.mass) / full - 1), 'rn': abs(float(out['text_rn'].sum()) / full - 1)}
        self.reset()
        return out, chk

    def _hook(self, li):
        def h(_m, _inp, o):
            if not self.on:
                return None
            w = o[1] if isinstance(o, (tuple, list)) and len(o) > 1 else None
            if w is None:
                self.missing = True
                return None
            w = w[0]                                          # [H, T, T], post-softmax
            if w.shape[-1] != self.T or w.shape[-2] != self.T:
                raise HookError(f'layer {li}: attention map {tuple(w.shape)}, expected T={self.T}')
            s, e = self.s, self.s + self.N
            if self.acc is None:
                self.acc = {k: torch.zeros(self.N, dtype=torch.float64, device=w.device)
                            for k in row_names(self.L)}
                self.mass, self.H = torch.zeros((), dtype=torch.float32, device=w.device), w.shape[0]
            col = w[:, :, s:e]
            r = lambda x: x.sum(dim=(0, 1)).float().double()
            txt = r(col[:, e:])
            b = col[:, e:].float()
            self.acc['audio'] += r(col[:, s:e])
            self.acc['text'] += txt
            self.acc['text_rn'] += (b / b.sum(-1, keepdim=True).clamp_min(1e-30)).sum(dim=(0, 1)).double()
            self.acc['last8'] += r(col[:, -8:])
            self.acc['last1'] += r(col[:, -1:])
            if li < self.L:
                self.acc[f'text_L{self.L}'] += txt
            self.mass += w[:, e:].sum(dtype=torch.float32)
            self.seen += 1
            # with output_attentions=True, keep transformers' recorders from holding every layer
            return (o[0], None) + tuple(o[2:]) if self.drop else None
        return h


@torch.no_grad()
def forward_targets(thinker, rs, pf, enc, tr, s, dev):
    """One full-audio forward pass (as _row_targets) -> (T, raw targets, row-sum checks).
    Weights come from the hooks with output_attentions=False, which stores nothing; True is
    tried only if self_attn returned no weights (the same fallback as _rb_early)."""
    N = enc.shape[0]; T = s + N + tr.shape[0]
    seq = torch.cat([pf, enc, tr], 0).unsqueeze(0)
    am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
    for oa in (False, True):
        rs.arm(s, N, T, drop=oa)
        try:
            thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, output_attentions=oa,
                    return_dict=True)
        finally:
            rs.on = False
        if not rs.missing:
            return (T,) + rs.take()
    raise HookError("self_attn returned no attention weights: load the thinker with attn='eager'")


def extract_item(proc, thinker, audio_tok, rs, it, a):
    pf, enc, tr, s, _ = M.build_seq(proc, thinker, audio_tok, it, a.device, a.arch)
    assert pf.shape[0] == s
    T, tg, chk = forward_targets(thinker, rs, pf, enc, tr, s, a.device)
    return pf, enc, tr, s, T, tg, chk


def record(it, bench, fit_keys, N, s, T, tg, chk):
    return {'rb_key': it['rb_key'], 'aid': it['aid'], 'bench': bench,
            'q': str(it['q']), 'opts': [str(o) for o in it['opts']], 'qtext': qtext(it),
            'gold': it.get('gold'), 'task': it.get('task'),
            'in_prior_fit': it['rb_key'] in fit_keys, 'rb_in_fit': bool(it.get('rb_in_fit')),
            'rb_fit_audio': bool(it.get('rb_fit_audio')), 'rb_fit_article': it.get('rb_fit_article'),
            'N': int(N), 's': int(s), 'T': int(T), 'sec': len(it['wav']) / 16000.0,
            'mass_err': chk['mass'], 'rn_err': chk['rn'],
            'targets': {k: torch.from_numpy(v.astype(np.float32)) for k, v in tg.items()}}


def _save(obj, fn):
    tmp = f'{fn}.tmp{os.getpid()}'
    torch.save(obj, tmp); os.replace(tmp, fn)       # atomic: a killed run leaves no half part


def _sha(p):
    try:
        return hashlib.sha1(open(p, 'rb').read()).hexdigest()[:12]
    except OSError:
        return None


def provenance(a):
    import transformers
    files = [os.path.abspath(__file__), M.__file__, sys.modules['model_loader'].__file__]
    return {'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'argv': ' '.join(sys.argv[1:]),
            'model_id': a.model_id, 'arch': a.arch, 'L': a.L, 'max_sec': a.max_sec,
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'code_sha1': {os.path.basename(p): _sha(p) for p in files}}


def write_manifest(odir, man):
    fn = os.path.join(odir, 'manifest.json')
    if os.path.exists(fn):
        old = json.load(open(fn))
        for k in ('parts_sha1', 'n_items', 'L', 'max_sec', 'model_id'):
            if old.get(k) != man.get(k):
                raise SystemExit(f'{fn}: {k} is {old.get(k)!r}, this run {man.get(k)!r}; '
                                 f'parts would mix, use another --out_dir')
    tmp = f'{fn}.tmp{os.getpid()}'
    json.dump(man, open(tmp, 'w'), indent=1); os.replace(tmp, fn)


@torch.no_grad()
def selfcheck(items, n, proc, thinker, audio_tok, rs, a):
    """Hooks against the harness's own target functions on the n shortest items. Exit 0 = pass."""
    import msweep_ablation_rb as AB          # for _row_targets; re-pins the same overlay msweep_mcq
    bad = [0]

    def cmp(name, x, ref, tol_rel=1e-3, tol_rho=0.9999):
        rel = float(np.max(np.abs(x - ref)) / (np.max(np.abs(ref)) + 1e-12)); rho = spearman(x, ref)
        ok = rel <= tol_rel and rho >= tol_rho; bad[0] += not ok
        print(f'    {name:10s} max rel diff {rel:.1e}  rho {rho:.6f}  {"ok" if ok else "FAIL"}', flush=True)

    dev, L = a.device, a.L
    for i in sorted(range(len(items)), key=lambda i: len(items[i]['wav']))[:n]:
        it = items[i]
        pf, enc, tr, s, T, tg, chk = extract_item(proc, thinker, audio_tok, rs, it, a)
        N = enc.shape[0]; e = s + N
        ok = chk['mass'] < 1e-2 and chk['rn'] < 1e-4; bad[0] += not ok
        print(f'  {it["rb_key"]}: N={N} T={T}; rows sum to 1 within {chk["mass"]:.1e}, '
              f'text_rn within {chk["rn"]:.1e}  {"ok" if ok else "FAIL"}', flush=True)
        # references from output_attentions (the harness's route), hooks off
        A = thinker(inputs_embeds=torch.cat([pf, enc, tr], 0).unsqueeze(0),
                    attention_mask=torch.ones((1, T), dtype=torch.long, device=dev),
                    use_cache=False, output_attentions=True, return_dict=True).attentions
        rsum = lambda rows, ls: np.sum([x[0, :, rows, s:e].sum(dim=(0, 1)).float().cpu().numpy()
                                        for x in ls], 0)
        cmp('text', tg['text'], rsum(slice(e, None), A))           # qwen_target_sweep raw_rows_text
        cmp(f'text_L{L}', tg[f'text_L{L}'], rsum(slice(e, None), A[:L]))   # capture(), obs_rows text
        cmp('last1', tg['last1'], rsum(slice(T - 1, None), A))
        cmp('text_rn', tg['text_rn'], np.sum([(y / y.sum(-1, keepdim=True)).sum(dim=(0, 1)).cpu().numpy()
                                              for y in (x[0, :, e:, s:e].float() for x in A)], 0))
        del A
        cmp('audio', tg['audio'], AB._row_targets(thinker, pf, enc, tr, s, dev)['audio'])
        cmp('last8', tg['last8'], M.observed_g(thinker, pf, enc, tr, s, 8, dev))
        enc2 = M.build_seq(proc, thinker, audio_tok, it, dev, a.arch)[1]
        same = bool(torch.equal(enc, enc2)); bad[0] += not same
        print(f'    encoder output deterministic: {same}', flush=True)
        o = next(x for x in items if x['q'] != it['q'])
        tg2 = extract_item(proc, thinker, audio_tok, rs, dict(it, q=o['q'], opts=o['opts']), a)[5]
        cmp('audio|q2', tg2['audio'], tg['audio'], tol_rel=1e-2, tol_rho=0.999)   # causal: same
        print(f'    text target, own vs another question: rho {spearman(tg2["text"], tg["text"]):.3f} '
              f'(information, not a check)', flush=True)
    print('SELFCHECK ' + ('PASS' if not bad[0] else f'FAIL ({bad[0]} checks)'), flush=True)
    return 0 if not bad[0] else 1


def main():
    ap = argparse.ArgumentParser(description='Encoder features + question-dependent attention targets, per MCQ item.')
    ap.add_argument('--bench', required=True, choices=sorted(LOADERS))
    ap.add_argument('--model_id', default=os.environ.get('AA_M3B', 'Qwen/Qwen2.5-Omni-3B'))
    ap.add_argument('--arch', default='qwen2_5')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--data_root', default=os.environ.get('AA_DATA_ROOT', './audio_attn/data'))
    ap.add_argument('--out_dir', default=os.path.join(os.environ.get('RESULTS_DIR', './audio_attn/results'), 'qcond'))
    ap.add_argument('--shard', default='0/1', help='i/k: parts i, i+k, ... (a clip and all its questions stay together)')
    ap.add_argument('--part_size', type=int, default=64, help='audio clips per part file')
    ap.add_argument('--L', type=int, default=2, help="Stage 2's cut layer, for the text_L<L> target")
    ap.add_argument('--max_sec', type=float, default=0.0,
                    help='truncate clips (0 = off, as the 3B MCQ runs); changes N, so the harness must match')
    ap.add_argument('--clip_list', default=CLIPS_JSON, help="the release prior's clip file, to check the MMSU fit ids")
    ap.add_argument('--selfcheck', type=int, default=0, help='check the hooks on the n shortest items, then exit')
    ap.add_argument('--smoke', type=int, default=0,
                    help='extract n items spread over the length range into <bench>/smoke*.pt, then exit')
    a = ap.parse_args()
    if os.environ.get('AA_FIT_N'):
        raise SystemExit("AA_FIT_N is set: the fit set would not be the release prior's")
    if '/' in os.environ.get('AA_SHARD', ''):
        raise SystemExit('unset AA_SHARD=i/k (it slices the item list); use --shard')
    os.environ['AA_FULLSET'] = '1'
    os.environ.pop('AA_RB_SHARD', None)
    si, sk = map(int, a.shard.split('/'))
    odir = os.path.join(a.out_dir, a.bench)
    os.makedirs(odir, exist_ok=True)

    fit, items = M.standard_split(a.bench, a.data_root, LOADERS)
    for it in items:
        it['aid'] = M._clip_id(it)               # audio content hash, the one rb_fit_audio uses
    if len({it['rb_key'] for it in items}) != len(items):
        raise SystemExit(f'{a.bench}: rb_key is not unique')
    fit_keys, fit_msg = prior_fit_keys(a.bench, fit, items, a.data_root, a.clip_list)
    print(f'[qcond] {a.bench}: {len(items)} items; release-prior fit set: {fit_msg}', flush=True)
    if a.max_sec > 0:
        lim = int(a.max_sec * 16000)
        for it in items:
            it['wav'] = it['wav'][:lim]
    by_aid = {}
    for it in items:
        by_aid.setdefault(it['aid'], []).append(it)
    aids = list(by_aid)
    parts = [aids[j:j + a.part_size] for j in range(0, len(aids), a.part_size)]
    P = len(parts)
    pfn = lambda j, ext='.pt': os.path.join(odir, f'part{j:04d}of{P:04d}{ext}')
    write_manifest(odir, {
        'bench': a.bench, 'n_items': len(items), 'n_aids': len(aids), 'n_parts': P,
        'part_size': a.part_size, 'parts_sha1': hashlib.sha1(json.dumps(parts).encode()).hexdigest(),
        'items_per_part': [sum(len(by_aid[x]) for x in p) for p in parts],
        'fit_keys': sorted(fit_keys), 'fit_check': fit_msg,
        'n_fit_aids': len({it['aid'] for it in items if it['rb_key'] in fit_keys}),
        'rows': list(row_names(a.L)), 'L': a.L, 'max_sec': a.max_sec, 'model_id': a.model_id,
        'arch': a.arch, 'targets': 'raw sums; train_qcond.zc z-scores each per clip'})

    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, a.device, attn='eager')
    _, layers, _, _ = ECV.get_core(thinker)
    rs = RowSums(layers, a.L)
    if a.selfcheck:
        sys.exit(selfcheck(items, a.selfcheck, proc, thinker, audio_tok, rs, a))
    prov = provenance(a)

    if a.smoke:
        srt = sorted(items, key=lambda x: len(x['wav']))
        its = [srt[int(i)] for i in np.unique(np.linspace(0, len(srt) - 1, a.smoke).round())]
        recs, feats = [], {}
        for it in its:
            t1 = time.time(); torch.cuda.reset_peak_memory_stats()
            _, enc, _, s, T, tg, chk = extract_item(proc, thinker, audio_tok, rs, it, a)
            print(f'  {it["rb_key"]}: {len(it["wav"]) / 16000:.0f} s, N={enc.shape[0]}, T={T}, '
                  f'{time.time() - t1:.2f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, '
                  f'row-sum err {chk["mass"]:.1e}', flush=True)
            feats.setdefault(it['aid'], enc.cpu().clone())
            recs.append(record(it, a.bench, fit_keys, enc.shape[0], s, T, tg, chk))
        _save(feats, os.path.join(odir, 'smoke.feats.pt'))
        _save({'meta': prov, 'items': recs, 'failed': []}, os.path.join(odir, 'smoke.pt'))
        print(f'[qcond] smoke: {len(recs)} items -> {odir}/smoke.pt', flush=True)
        return

    done = lambda j: os.path.exists(pfn(j)) and os.path.exists(pfn(j, '.feats.pt'))
    todo = [j for j in range(P) if j % sk == si and not done(j)]
    n_todo = sum(len(by_aid[x]) for j in todo for x in parts[j])
    print(f'[qcond] {a.bench}: {P} parts of <= {a.part_size} clips; shard {a.shard}: '
          f'{len(todo)} parts ({n_todo} items) to do', flush=True)
    t0, n_done, n_oom_run = time.time(), 0, 0
    for j in todo:
        recs, feats, failed, mism = [], {}, [], 0
        tp = time.time(); torch.cuda.reset_peak_memory_stats()
        for aid in parts[j]:
            for it in by_aid[aid]:
                sec = len(it['wav']) / 16000.0
                try:
                    _, enc, _, s, T, tg, chk = extract_item(proc, thinker, audio_tok, rs, it, a)
                    n_oom_run = 0
                except HookError:
                    raise
                except torch.cuda.OutOfMemoryError:
                    # never skip silently; drop the hook's references first, or nothing is freed
                    rs.reset(); gc.collect(); torch.cuda.empty_cache()
                    n_oom_run += 1
                    failed.append({'rb_key': it['rb_key'], 'aid': aid, 'err': 'OOM', 'sec': sec})
                    print(f'  OOM {it["rb_key"]} ({sec:.0f} s) [{n_oom_run} in a row]', flush=True)
                    if n_oom_run >= OOM_RUN_ABORT:
                        raise RuntimeError(f'{n_oom_run} OOMs in a row: allocator poisoned, aborting')
                    continue
                except Exception as ex:
                    rs.reset(); torch.cuda.empty_cache()
                    failed.append({'rb_key': it['rb_key'], 'aid': aid, 'err': str(ex)[:200], 'sec': sec})
                    print(f'  error {it["rb_key"]}: {str(ex)[:120]}', flush=True)
                    continue
                if chk['mass'] > 1e-2:
                    print(f'  WARNING {it["rb_key"]}: attention rows sum to 1 only within {chk["mass"]:.3f}', flush=True)
                ec = enc.cpu()
                if aid not in feats:
                    feats[aid] = ec.clone()
                elif not torch.equal(feats[aid], ec):
                    mism += 1                    # same audio, different encoder output: report it
                recs.append(record(it, a.bench, fit_keys, enc.shape[0], s, T, tg, chk))
                n_done += 1
                if n_done % 50 == 0:
                    el = time.time() - t0
                    print(f'  {n_done}/{n_todo} items, {el / 60:.1f} min, ETA '
                          f'{el / n_done * (n_todo - n_done) / 60:.1f} min', flush=True)
        meta = dict(prov, part=j, n_parts=P, aids=parts[j], n_items=len(recs), n_failed=len(failed),
                    enc_mismatch=mism, sec=time.time() - tp,
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        _save(feats, pfn(j, '.feats.pt'))
        _save({'meta': meta, 'items': recs, 'failed': failed}, pfn(j))   # written last: marks the part done
        print(f'[qcond] {a.bench} part {j + 1}/{P}: {len(recs)} items, {len(failed)} failed, '
              f'{mism} encoder mismatches, {meta["sec"] / 60:.1f} min, peak {meta["peak_gib"]:.1f} GiB',
              flush=True)
    print(f'[qcond] {a.bench} shard {a.shard} done: {n_done} items in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
