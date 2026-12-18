#!/usr/bin/env python
"""LongNat throughput under a well-engineered deployment (PREREG Addendum 5). Timing only.

Imports the frozen harness (code/longnat_qa.py, md5 064e85102ab7c52df5649acbc66206d8) and changes
nothing in it. Every configuration below applies to every arm alike, the references included.

Stages (each writes <out>/<arch>/<stage>.jsonl and a <stage>.done marker; resumable per stage)
  sanity  batch-1 cold, longnat_qa.time_one unchanged (the preregistered protocol, same box)
  t1enc   encoder only: harness loop vs segment-exact attention (loop / one batched call, CPU or GPU
          feature extraction); stage times and max |diff| of the audio tokens against the harness
  t1      batch-1 cold, time_one unchanged, with H.encode replaced by the fast encoder
  t2b     per-recording reuse: audio-prefix KV cached once per recording, then per question only
          the question rows (single-pass arms), or the question rows through layers < L plus the
          replay of the K kept tokens (Stage-2 and FastV). Components timed separately.
  t3      batched throughput: B questions from B different recordings, length-bucketed by N,
          right-padded, cold (encoder included), B in --Bs
  maxb    largest B whose thinker pass fits, on the longest recording of the subset (not timed)

T2a (amortising encoder + query-independent selection over each recording's question count) is
composed from t1's measured stage times by code/longnat_throughput_table.py; no GPU run.
"""
from __future__ import annotations
import os, sys, json, time, argparse, math, socket, subprocess, hashlib, traceback

HOME = os.path.expanduser('~')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F

import longnat_qa as LQ                     # frozen; import side effect: sdpa -> LQ._tapped_sdpa
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ARMS = {'qwen3': ['noaudio', 'full', 's2prec@cons', 's2prec@aggr', 's1@cons', 's1@aggr', 'dart@aggr',
                  'fastv@aggr'],
        'qwen2_5': ['noaudio', 'trunc', 's2prec@cons', 's2prec@aggr', 's1@cons', 's1@aggr', 'dart@aggr',
                    'fastv@aggr']}
SINGLE = ('noaudio', 'full', 'trunc', 's1', 'dart')
STAGED = ('s2prec', 'fastv')


def log(*x):
    print(time.strftime('%H:%M:%S'), *x, flush=True)


def split_key(k):
    return (k.split('@')[0], k.split('@')[1]) if '@' in k else (k, None)


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def sync():
    torch.cuda.synchronize()


def cleanup():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- GPU exclusivity
def foreign_pids():
    """Compute processes on our physical GPU other than this one (PREREG 7: nothing else runs)."""
    g = os.environ.get('AA_PHYS_GPU', '')
    if not g:
        return None
    try:
        out = subprocess.run(['nvidia-smi', '-i', g, '--query-compute-apps=pid', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return [int(p) for p in out if p.strip().isdigit() and int(p) != os.getpid()]
    except Exception:
        return None


def other_gpus():
    """Compute processes on the host's other GPUs (co-tenancy record; PREREG 7 allows an accuracy job there)."""
    g = os.environ.get('AA_PHYS_GPU', '')
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_bus_id,pid,used_memory', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        bus = subprocess.run(['nvidia-smi', '--query-gpu=index,pci.bus_id', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        idx = {b.split(',')[1].strip(): b.split(',')[0].strip() for b in bus}
        d = {}
        for l in out:
            b, pid, mem = [x.strip() for x in l.split(',')]
            gi = idx.get(b, b)
            if gi != g:
                d.setdefault(gi, []).append(f'{pid}:{mem}')
        return d
    except Exception as ex:
        return {'error': str(ex)[:80]}


def own_dir(odir):
    """One run per output dir: a second process (e.g. the GPU0 chain's 3B after the GPU1 3B started) exits."""
    p = os.path.join(odir, 'RUNNING')
    if os.path.exists(p):
        try:
            host, pid = open(p).read().split()[:2]
            if host == socket.gethostname() and LQ.pid_alive(int(pid)) and int(pid) != os.getpid():
                raise SystemExit(f'{odir} is owned by live pid {pid}; exiting without running')
        except (ValueError, OSError):
            pass
    open(p, 'w').write(f'{socket.gethostname()} {os.getpid()} {LQ.now()} gpu={os.environ.get("AA_PHYS_GPU")}\n')
    import atexit
    atexit.register(lambda: os.path.exists(p) and open(p).read().split()[1:2] == [str(os.getpid())] and os.remove(p))


# ----------------------------------------------------------------------------- segment-exact attention
class Seg:
    on = False
    ids = set()
    bounds = None
    calls = 0
    ck = None
    cb = None


SEG = Seg()


def seg_attn(q, k, v, b, scaling):
    """Attention restricted to the segments [b[i], b[i+1]) of a (1, H, S, D) sequence. Equal-length
    segments run as one batched no-mask sdpa call. Returns the sdpa_attention_forward layout."""
    H, S, D = q.shape[1], q.shape[2], q.shape[3]
    bt = torch.tensor(b, dtype=torch.long)
    lens, starts = bt[1:] - bt[:-1], bt[:-1]
    out = torch.empty_like(q)
    q0, k0, v0, o0 = q[0], k[0], v[0], out[0]
    for Lg in torch.unique(lens).tolist():
        st = starts[lens == Lg].to(q.device)
        ns = st.numel()
        idx = (st[:, None] + torch.arange(Lg, device=q.device)[None]).reshape(-1)
        qs = q0.index_select(1, idx).view(H, ns, Lg, D).transpose(0, 1).contiguous()
        ks = k0.index_select(1, idx).view(H, ns, Lg, D).transpose(0, 1).contiguous()
        vs = v0.index_select(1, idx).view(H, ns, Lg, D).transpose(0, 1).contiguous()
        o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=None, dropout_p=0.0, is_causal=False,
                                           scale=scaling)
        o0.index_copy_(1, idx, o.transpose(0, 1).reshape(H, ns * Lg, D))
    return out.transpose(1, 2).contiguous(), None


def install_seg(H):
    """3B: its tower attends inside 2-s chunks (cu_seqlens) through a dense S x S mask; replaced by
    per-chunk attention (what its FA2 varlen path computes). 30B: its tower attends globally inside
    one call under sdpa; with several 300-s windows in one call, attention is kept inside each
    window, which is what the harness's one-call-per-window loop computes."""
    tower = H.thinker.audio_tower
    SEG.ids = {id(l.self_attn) for l in tower.layers}
    prev = ALL_ATTENTION_FUNCTIONS['sdpa']

    def disp(module, query, key, value, attention_mask, **kw):
        if SEG.on and id(module) in SEG.ids:
            SEG.calls += 1
            if H.arch == 'qwen3':
                b = SEG.bounds
            else:
                cu = kw['cu_seq_lens_q']
                ck = (cu.data_ptr(), cu.numel())
                if SEG.ck != ck:                  # one host read per tower call, not per layer
                    SEG.ck, SEG.cb = ck, cu.tolist()
                b = SEG.cb
            if len(b) == 2 and H.arch == 'qwen3':
                return prev(module, query, key, value, None, **kw)   # one window: the original call
            return seg_attn(query, key, value, b, kw.get('scaling', module.scaling))
        return prev(module, query, key, value, attention_mask, **kw)

    ALL_ATTENTION_FUNCTIONS['sdpa'] = disp
    if H.arch == 'qwen2_5':
        orig = tower._prepare_attention_mask

        def pam(x, cu):
            return None if SEG.on else orig(x, cu)
        tower._prepare_attention_mask = pam
        H.n_tok = lambda T: int(tower._get_feat_extract_output_lengths(torch.tensor(T))[1])
    else:
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths as f3

        def hook(mod, args, kwargs):
            fl = kwargs.get('feature_lens')
            n = f3(fl).tolist()
            SEG.bounds = [0] + list(np.cumsum(n).astype(int))
        tower.register_forward_pre_hook(hook, with_kwargs=True)
        H.n_tok = lambda T: int(f3(torch.tensor(T)))


# ----------------------------------------------------------------------------- fast encoder
def feats_group(H, segs, fe_dev):
    """Feature extraction for a list of windows, with the harness's processor kwargs per window."""
    out = []
    if H.arch == 'qwen2_5':
        f = H.fe(segs, sampling_rate=16000, padding='max_length', return_attention_mask=True,
                 return_tensors='pt', device=fe_dev)
        for i in range(len(segs)):
            out.append((f['input_features'][i], f['attention_mask'][i]))
        return out
    groups = {}
    for i, s in enumerate(segs):
        groups.setdefault(len(s), []).append(i)
    out = [None] * len(segs)
    for L, idx in groups.items():
        f = H.fe([segs[i] for i in idx], sampling_rate=16000, padding=True, return_attention_mask=True,
                 truncation=False, max_length=max(L, 16000), return_tensors='pt', device=fe_dev)
        for j, i in enumerate(idx):
            out[i] = (f['input_features'][j], f['attention_mask'][j])
    return out


@torch.no_grad()
def tower_group(H, feats):
    T = max(int(x.shape[-1]) for x, _ in feats)
    X = torch.zeros(len(feats), feats[0][0].shape[0], T, dtype=feats[0][0].dtype)
    M = torch.zeros(len(feats), T, dtype=feats[0][1].dtype)
    for i, (x, m) in enumerate(feats):
        X[i, :, :x.shape[-1]] = x
        M[i, :m.shape[-1]] = m
    SEG.ck = None
    e = H.tower(X, M)
    n = [H.n_tok(int(m.sum())) for _, m in feats]
    if sum(n) != e.shape[0]:
        raise RuntimeError(f'tower returned {e.shape[0]} tokens, expected {sum(n)}')
    return list(torch.split(e, n, 0))


@torch.no_grad()
def encode_cfg(H, wavs, mws, batched=True, seg=True, fe_dev='cuda', win_per_call=48, timed=True):
    """Encode several recordings. Returns ([eN per recording], stats). batched: all windows of all
    recordings through one tower call per win_per_call windows; otherwise one call per window."""
    items = []
    for r, (w, mw) in enumerate(zip(wavs, mws)):
        for (a0, b0) in H.windows(len(w), mw):
            items.append((r, a0, b0))
    if batched and not seg:
        raise ValueError('batched windows need segment-exact attention')
    SEG.on = seg
    try:
        t0 = time.perf_counter()
        fe_s = tw_s = 0.0
        outs = []
        step = win_per_call if batched else 1
        for c0 in range(0, len(items), step):
            chunk = items[c0:c0 + step]
            ta = time.perf_counter()
            if batched:
                feats = feats_group(H, [wavs[r][a0:b0] for r, a0, b0 in chunk], fe_dev)
            else:
                r, a0, b0 = chunk[0]
                if fe_dev == 'cpu':
                    feats = [tuple(t[0] for t in H.features(wavs[r][a0:b0]))]
                else:
                    feats = feats_group(H, [wavs[r][a0:b0]], fe_dev)
            tb = time.perf_counter()
            outs += tower_group(H, feats)
            if timed:
                sync()
            tc = time.perf_counter()
            fe_s += tb - ta
            tw_s += tc - tb
        per = [[] for _ in wavs]
        for (r, _, _), e in zip(items, outs):
            per[r].append(e)
        eNs = [torch.cat(p, 0) if len(p) > 1 else p[0] for p in per]
        if timed:
            sync()
        tot = time.perf_counter() - t0
    finally:
        SEG.on = False
    nw = [sum(1 for it in items if it[0] == r) for r in range(len(wavs))]
    enc_samples = []
    for r in range(len(wavs)):
        last = [b0 for (rr, a0, b0) in items if rr == r]
        enc_samples.append(last[-1] if last else 0)
    return eNs, {'fe_s': fe_s, 'tower_s': tw_s, 'encoder_s': tot, 'n_windows': nw, 'enc_samples': enc_samples}


def make_fast_encode(H, a):
    """Drop-in for Harness.encode (same signature and return) using the T1 encoder."""
    def enc(wav, max_windows=None, timed=False):
        eNs, st = encode_cfg(H, [wav], [max_windows], batched=True, seg=True, fe_dev=a.fe_dev,
                             win_per_call=a.win_per_call, timed=timed)
        return eNs[0], {'fe_s': st['fe_s'], 'tower_s': st['tower_s'], 'n_windows': st['n_windows'][0],
                        'enc_samples': st['enc_samples'][0]}
    return enc


# ----------------------------------------------------------------------------- batched / offset tap
class BTap:
    """The harness Tap's arithmetic (LQ.Tap.rows), per sequence of a right-padded batch, and for a
    query block that starts at absolute position qoff (question rows over a cached prefix)."""

    def __init__(self, watch, hc):
        self.on = False
        self.watch = watch
        self.hc = hc

    def start(self, specs):
        self.specs = specs                    # [(s, n, r0, S_b, qoff)]
        self.cum = [None] * len(specs)
        self.seen = []
        self.on = True

    @torch.no_grad()
    def rows(self, module, l, q, k):
        H = q.shape[1]
        g = H // k.shape[1]
        for b, (s, n, r0, Sb, qoff) in enumerate(self.specs):
            kb = k[b:b + 1, :, :Sb, :]
            kk = kb if g == 1 else kb[:, :, None, :, :].expand(1, kb.shape[1], g, Sb, kb.shape[3]).reshape(
                1, H, Sb, kb.shape[3])
            qq = q[b:b + 1, :, r0 - qoff:Sb - qoff, :]
            i = torch.arange(r0, Sb, device=q.device)[:, None]
            j = torch.arange(Sb, device=q.device)[None, :]
            future = j > i
            out = torch.empty(H, n, dtype=q.dtype, device=q.device)
            for h0 in range(0, H, self.hc):
                w = torch.matmul(qq[:, h0:h0 + self.hc], kk[:, h0:h0 + self.hc].transpose(2, 3)) * module.scaling
                w = w.masked_fill(future, float('-inf'))
                p = torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
                del w
                out[h0:h0 + self.hc] = p[0, :, :, s:s + n].sum(dim=1)
                del p
            c = out.float().cpu().numpy().astype(np.float64)
            self.cum[b] = c if self.cum[b] is None else self.cum[b] + c
        self.seen.append(l)


class use_tap:
    def __init__(self, t):
        self.t = t

    def __enter__(self):
        self.old = LQ.TAP
        LQ.TAP = self.t

    def __exit__(self, *x):
        self.t.on = False
        LQ.TAP = self.old


class GatherHead(torch.nn.Module):
    """LastOnly when idx is None; otherwise the head at each sequence's last real position."""

    def __init__(self, head):
        super().__init__()
        self.head = head
        self.idx = None

    def forward(self, h):
        if self.idx is None:
            return self.head(h[:, -1:, :])
        return self.head(h[torch.arange(h.shape[0], device=h.device), self.idx][:, None, :])


# ----------------------------------------------------------------------------- batched thinker
def pad_stack(H, seqs):
    Lm = max(int(x.shape[0]) for x in seqs)
    X = torch.zeros(len(seqs), Lm, seqs[0].shape[1], dtype=seqs[0].dtype, device=H.dev)
    for i, x in enumerate(seqs):
        X[i, :x.shape[0]] = x
    return X, [int(x.shape[0]) for x in seqs]


@torch.no_grad()
def fwd_batch(H, seqs):
    X, lens = pad_stack(H, seqs)
    am = torch.ones(X.shape[:2], dtype=torch.long, device=H.dev)
    H.gh.idx = torch.tensor([l - 1 for l in lens], device=H.dev)
    try:
        out = H.thinker(inputs_embeds=X, attention_mask=am, use_cache=False, return_dict=True)
    finally:
        H.gh.idx = None
    return out.logits[:, -1], sum(lens) / (len(lens) * X.shape[1])


@torch.no_grad()
def prefix_batch(H, pfs, auds, trs):
    seqs = [torch.cat([p, a_, t], 0) for p, a_, t in zip(pfs, auds, trs)]
    X, lens = pad_stack(H, seqs)
    am = torch.ones(X.shape[:2], dtype=torch.long, device=H.dev)
    specs = [(p.shape[0], a_.shape[0], p.shape[0] + a_.shape[0], L, 0) for p, a_, L in zip(pfs, auds, lens)]
    cap = {}

    def hook(mod, args, kwargs):
        cap['x'] = (args, kwargs)
        raise LQ._Stop
    tap = BTap(LQ.TAP.watch, LQ.TAP.hc)
    h = H.layers[H.L].register_forward_pre_hook(hook, with_kwargs=True)
    with use_tap(tap):
        tap.start(specs)
        try:
            H.thinker(inputs_embeds=X, attention_mask=am, use_cache=False, return_dict=True)
        except LQ._Stop:
            pass
        finally:
            h.remove()
    if tap.seen != list(range(H.L)) or 'x' not in cap:
        raise RuntimeError(f'tap saw {tap.seen}')
    return cap['x'], tap.cum, lens, sum(lens) / (len(lens) * X.shape[1])


@torch.no_grad()
def replay_batch(H, capx, keeps):
    """Layers L.. on each sequence's kept positions (right-padded), positions = the kept positions of
    the prefix (RoPE recomputed at those positions: elementwise, identical to slicing the prefix's)."""
    args, kw = capx
    hid = args[0]
    B = len(keeps)
    Lm = max(len(k) for k in keeps)
    X = torch.zeros(B, Lm, hid.shape[2], dtype=hid.dtype, device=hid.device)
    pos = torch.zeros(B, Lm, dtype=torch.long, device=hid.device)
    for b, kp in enumerate(keeps):
        kt = torch.as_tensor(kp, dtype=torch.long, device=hid.device)
        X[b, :len(kp)] = hid[b].index_select(0, kt)
        pos[b, :len(kp)] = kt
        if len(kp) < Lm:
            pos[b, len(kp):] = kt[-1] + 1 + torch.arange(Lm - len(kp), device=hid.device)
    pos3 = pos[None].expand(3, B, Lm)
    cos, sin = H.core.rotary_emb(X, pos3)
    nkw = {}
    for k_, v in kw.items():
        if k_ == 'position_embeddings':
            nkw[k_] = (cos, sin)
        elif k_ == 'position_ids':
            nkw[k_] = None if v is None else pos
        elif k_ == 'cache_position':
            nkw[k_] = torch.arange(Lm, device=hid.device)
        elif k_ in ('past_key_values', 'past_key_value'):
            nkw[k_] = None
        elif k_ in ('use_cache', 'output_attentions', 'output_router_logits'):
            nkw[k_] = False
        elif k_ == 'attention_mask':
            if v is not None:
                raise RuntimeError('captured attention_mask is not None; batched replay assumes sdpa causal')
            nkw[k_] = None
        elif torch.is_tensor(v):
            raise RuntimeError(f'unhandled tensor kwarg {k_} in the layer-L capture')
        else:
            nkw[k_] = v
    h = X
    for i in range(H.L, len(H.layers)):
        o = H.layers[i](h, **nkw)
        h = o[0] if isinstance(o, tuple) else o
    h = H.norm(h)
    last = torch.tensor([len(k) - 1 for k in keeps], device=h.device)
    return H.lm_head(h[torch.arange(B, device=h.device), last])


# ----------------------------------------------------------------------------- data
def build_subset(H, a):
    stories, info = LQ.load_manifest(a.data_root)
    sub = stories[::a.stride]
    if a.max_stories:
        sub = sub[:a.max_stories]
    items = []
    for st in sub:
        q = LQ.q_subset(st['questions'], 'time1')[0]
        wav = LQ.load_wav(a.data_root, st)
        P_max = max(len(pf) + len(tr) for pf, tr in (H.prompt_ids(qq) for qq in st['questions']))
        items.append({'st': st, 'q': q, 'wav': wav, 'P_max': P_max, 'n_q': len(st['questions'])})
    return items, info


def fill_N(H, a, items):
    """N per recording (a property of the duration), from one untimed encode, as run_time does."""
    for it in items:
        with torch.no_grad():
            it['N'] = int(H.encode(it['wav'])[0].shape[0])
        it['B'] = H.budget(it['N'], it['P_max'], LQ.POINTS[H.arch])
        cleanup()


def infeasible(H, it, arm, p):
    B = it['B']
    if arm in ('full', 'fastv') and not B['full_ok']:
        return {'status': 'INFEASIBLE_N', 'N': it['N']}
    if arm == 'trunc' and B['M_trunc'] >= it['N']:
        return {'status': 'same_as_full', 'N': it['N']}
    if p is not None and not B['points'][p]['feasible']:
        return {'status': 'INFEASIBLE_K', 'N': it['N'], 'K': B['points'][p]['K']}
    return None


def base_rec(H, it, key):
    st, q = it['st'], it['q']
    return {'story_id': st['story_id'], 'qid': q['qid'], 'arm': key, 'n_q': it['n_q'], 'N': it['N'],
            'duration_s': st['duration_s'], 'answer_idx': int(q['answer_idx'])}


class Out:
    def __init__(self, path):
        self.path = path
        if os.path.exists(path):
            os.replace(path, path + f'.partial_{int(time.time())}')
        self.f = open(path, 'a')

    def w(self, r):
        r['t'] = LQ.now()
        self.f.write(json.dumps(r) + '\n')
        self.f.flush()


# ----------------------------------------------------------------------------- stages
def stage_cold(H, R, a, items, arms, out, tag):
    points = LQ.POINTS[H.arch]
    log(f'[{tag}] warm-up (discarded) on {items[0]["st"]["story_id"]}')
    for key in arms:
        arm, p = split_key(key)
        if not infeasible(H, items[0], arm, p):
            LQ.time_one(H, R, a, items[0]['st'], items[0]['q'], items[0]['wav'], arm, p, points, items[0]['P_max'])
            cleanup()
    for it in items:
        st, q = it['st'], it['q']
        fp, og = foreign_pids(), other_gpus()
        order = list(arms)
        np.random.default_rng(LQ.qseed(st['story_id'], q['qid'], 'order', 0)).shuffle(order)
        for key in order:
            arm, p = split_key(key)
            r = infeasible(H, it, arm, p) or LQ.time_one(H, R, a, st, q, it['wav'], arm, p, points, it['P_max'])
            r.update(base_rec(H, it, key))
            r.update(type=tag, foreign_pids=fp, other_gpus=og)
            out.w(r)
            cleanup()
        log(f'[{tag}] {st["story_id"]} done')


def stage_t1enc(H, a, items, out):
    cfgs = [('harness', None), ('loop_seg_cpufe', dict(batched=False, seg=True, fe_dev='cpu')),
            ('batch_seg_cpufe', dict(batched=True, seg=True, fe_dev='cpu')),
            ('batch_seg_gpufe', dict(batched=True, seg=True, fe_dev='cuda'))]

    def run(cfg, wav):
        sync()
        t0 = time.perf_counter()
        if cfg is None:
            e, st = H.encode(wav, timed=True)
            sync()
            return e, {'fe_s': st['fe_s'], 'tower_s': st['tower_s'], 'encoder_s': time.perf_counter() - t0,
                       'n_windows': st['n_windows']}
        es, st = encode_cfg(H, [wav], [None], win_per_call=a.win_per_call, **cfg)
        st['n_windows'] = st['n_windows'][0]
        st.pop('enc_samples')
        return es[0], st

    for name, cfg in cfgs:                     # warm-up
        run(cfg, items[0]['wav'])
        cleanup()
    for it in items:
        ref, _ = run(None, it['wav'])
        ref = ref.float()
        for name, cfg in cfgs:
            torch.cuda.reset_peak_memory_stats()
            e, st = run(cfg, it['wav'])
            d = (e.float() - ref).abs() if e.shape == ref.shape else None
            r = base_rec(H, it, name)
            r.update(type='t1enc', cfg=name, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in st.items()},
                     shape_ok=bool(e.shape == ref.shape),
                     max_abs_diff=None if d is None else float(d.max()),
                     mean_abs_diff=None if d is None else float(d.mean()),
                     ref_abs_mean=float(ref.abs().mean()),
                     cos_min=None if d is None else float(F.cosine_similarity(e.float(), ref, dim=1).min()),
                     peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))
            out.w(r)
            del e
            cleanup()
        del ref
        cleanup()
        log(f'[t1enc] {it["st"]["story_id"]} done')


# ---- T2b: reuse across the questions of one recording
def _mkcache(H):
    from transformers import DynamicCache
    return DynamicCache()


def _kv_bytes(c):
    n = 0
    for lyr in getattr(c, 'layers', []):
        for t in (getattr(lyr, 'keys', None), getattr(lyr, 'values', None)):
            if torch.is_tensor(t):
                n += t.numel() * t.element_size()
    return n


@torch.no_grad()
def t2b_single_build(H, pre):
    am = torch.ones((1, pre.shape[0]), dtype=torch.long, device=H.dev)
    c = _mkcache(H)
    H.thinker(inputs_embeds=pre[None], attention_mask=am, past_key_values=c, use_cache=True, return_dict=True)
    return c


def _qpos(S0, t, dev):
    p = torch.arange(S0, S0 + t, device=dev)
    return p.view(1, 1, -1).expand(3, 1, -1), p


@torch.no_grad()
def t2b_single_q(H, c, S0, tr):
    t = tr.shape[0]
    pos3, cp = _qpos(S0, t, H.dev)
    am = torch.ones((1, S0 + t), dtype=torch.long, device=H.dev)
    out = H.thinker(inputs_embeds=tr[None], attention_mask=am, past_key_values=c, position_ids=pos3,
                    cache_position=cp, use_cache=True, return_dict=True)
    c.crop(S0)
    return out.logits[:, -1]


@torch.no_grad()
def t2b_staged_build(H, pre):
    """Layers < L on [prompt prefix, audio] with the KV cached; keep layer L's input for the prefix."""
    am = torch.ones((1, pre.shape[0]), dtype=torch.long, device=H.dev)
    c = _mkcache(H)
    cap = {}

    def hook(mod, args, kwargs):
        cap['x'] = (args, kwargs)
        raise LQ._Stop
    h = H.layers[H.L].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        H.thinker(inputs_embeds=pre[None], attention_mask=am, past_key_values=c, use_cache=True, return_dict=True)
    except LQ._Stop:
        pass
    finally:
        h.remove()
    return c, cap['x']


@torch.no_grad()
def t2b_staged_q(H, c, capx_pre, s, n, tr):
    """Question rows through layers < L over the cached prefix (tap: the harness arithmetic at absolute
    positions), then the capture at layer L for the full [prefix, question] sequence."""
    S0 = s + n
    t = tr.shape[0]
    pos3, cp = _qpos(S0, t, H.dev)
    am = torch.ones((1, S0 + t), dtype=torch.long, device=H.dev)
    cap = {}

    def hook(mod, args, kwargs):
        cap['x'] = (args, kwargs)
        raise LQ._Stop
    tap = BTap(LQ.TAP.watch, LQ.TAP.hc)
    h = H.layers[H.L].register_forward_pre_hook(hook, with_kwargs=True)
    with use_tap(tap):
        tap.start([(s, n, S0, S0 + t, S0)])
        try:
            H.thinker(inputs_embeds=tr[None], attention_mask=am, past_key_values=c, position_ids=pos3,
                      cache_position=cp, use_cache=True, return_dict=True)
        except LQ._Stop:
            pass
        finally:
            h.remove()
    c.crop(S0)
    if tap.seen != list(range(H.L)):
        raise RuntimeError(f'tap saw {tap.seen}')
    (pa, pk), (qa, qk) = capx_pre, cap['x']
    hid = torch.cat([pa[0], qa[0]], 1)
    kw = {}
    for k_, v in pk.items():
        if k_ == 'position_embeddings':
            kw[k_] = tuple(torch.cat([x, y], -2) for x, y in zip(v, qk[k_]))
        elif k_ == 'position_ids':
            kw[k_] = None if v is None else torch.cat([v, qk[k_]], -1)
        elif k_ == 'cache_position':
            kw[k_] = torch.cat([v, qk[k_]], 0)
        elif k_ == 'attention_mask':
            kw[k_] = None
        else:
            kw[k_] = v
    return ((hid,), kw), tap.cum[0], S0 + t


def stage_t2b(H, R, a, items, arms, out):
    points = LQ.POINTS[H.arch]
    fast = make_fast_encode(H, a)

    def one(it, key, eN, timed=True):
        arm, p = split_key(key)
        pf_ids, tr_ids = H.prompt_ids(it['q'])
        pf, tr = H.embed(pf_ids), H.embed(tr_ids)
        s, t = pf.shape[0], tr.shape[0]
        N = eN.shape[0]
        T = {}
        sync(); t0 = time.perf_counter()
        extra = {}
        if arm in ('full', 'trunc', 's1', 'dart'):
            if arm == 'full':
                au = eN
            elif arm == 'trunc':
                M = int(min(N, H.MAXPOS - it['P_max']))
                au = eN[:M]
            else:
                K = it['B']['points'][p]['K']
                idx = np.sort(np.argsort(H.prior(eN))[-K:]) if arm == 's1' else H.dart(eN, K)
                au = eN[torch.from_numpy(idx).to(H.dev)]
            sync(); t1 = time.perf_counter()
            c = t2b_single_build(H, torch.cat([pf, au], 0))
            sync(); t2 = time.perf_counter()
            S0 = s + au.shape[0]
            lg1 = t2b_single_q(H, c, S0, tr)
            sync(); t3 = time.perf_counter()
            lg = t2b_single_q(H, c, S0, tr)
            sync(); t4 = time.perf_counter()
            T.update(select_s=t1 - t0, build_s=t2 - t1, qpass1_s=t3 - t2, qpass_s=t4 - t3)
            extra.update(cached_tok=S0, tok_q=t, kv_gb=round(_kv_bytes(c) / 2 ** 30, 4))
            del c
        else:
            bp = it['B']['points'][p]
            K, mK = bp['K'], bp['mK_eff']
            if arm == 'fastv':
                au, idx1, sc = eN, None, None
                n = N
            else:
                sc = H.prior(eN)
                idx1 = np.sort(np.argsort(sc)[-mK:])
                au = eN[torch.from_numpy(idx1).to(H.dev)]
                n = mK
            sync(); t1 = time.perf_counter()
            c, capx_pre = t2b_staged_build(H, torch.cat([pf, au], 0))
            sync(); t2 = time.perf_counter()
            res = []
            for rep in range(2):
                sync(); ta = time.perf_counter()
                capx, cum, S = t2b_staged_q(H, c, capx_pre, s, n, tr)
                sync(); tb = time.perf_counter()
                if arm == 'fastv':
                    sel = np.argsort(cum.sum(0))[-K:]
                    keep = H.keep_idx(s, sel, N, S)
                else:
                    obs = LQ.MSA.pr(cum.sum(0))
                    prk = LQ.MSA.pr(sc[idx1])
                    conf = LQ.MSA.pr(cum.mean(0) / (cum.std(0) + 1e-8))
                    v = conf * obs + (1 - conf) * prk
                    keep = H.keep_idx(s, np.argsort(v)[-K:], mK, S)
                tc = time.perf_counter()
                lg = H.replay(capx, keep, S)[None]
                sync(); td = time.perf_counter()
                res.append((tb - ta, tc - tb, td - tc, lg))
            lg1 = res[0][3]
            T.update(select_s=t1 - t0, build_s=t2 - t1, qpass1_s=sum(res[0][:3]), qpass_s=sum(res[1][:3]),
                     qprefix_s=res[1][0], fuse_s=res[1][1], replay_s=res[1][2])
            extra.update(cached_tok=s + n, tok_q=t, K=K, mK=mK, kv_gb=round(_kv_bytes(c) / 2 ** 30, 4),
                         hidL_gb=round(capx_pre[0][0].numel() * 2 / 2 ** 30, 4))
            del c, capx_pre
        sc4 = H.letter_scores(lg)[0]
        sc41 = H.letter_scores(lg1)[0]
        r = LQ.rec_ok(sc4, int(it['q']['answer_idx']), **extra)
        r.update({k: round(v, 5) for k, v in T.items()})
        r['pass1_same_pred'] = bool(int(np.argmax(sc41)) == r['pred'])
        r['pass1_max_dsc'] = float(np.abs(sc41 - sc4).max())
        r['peak_mem_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        return r

    ar = [k for k in arms if split_key(k)[0] != 'noaudio']
    eN0 = fast(items[0]['wav'])[0]
    for key in ar:                              # warm-up
        arm, p = split_key(key)
        if not infeasible(H, items[0], arm, p):
            one(items[0], key, eN0)
            cleanup()
    del eN0
    for it in items:
        fp, og = foreign_pids(), other_gpus()
        eN = fast(it['wav'])[0]
        for key in ar:
            arm, p = split_key(key)
            torch.cuda.reset_peak_memory_stats()
            bad = infeasible(H, it, arm, p)
            if bad:
                r = bad
            else:
                try:
                    r = one(it, key, eN)
                except torch.cuda.OutOfMemoryError:
                    cleanup()
                    r = {'status': 'OOM'}
            r.update(base_rec(H, it, key))
            r.update(type='t2b', foreign_pids=fp, other_gpus=og)
            out.w(r)
            cleanup()
        del eN
        cleanup()
        log(f'[t2b] {it["st"]["story_id"]} done')


# ---- T3: batched throughput across recordings
@torch.no_grad()
def run_batch(H, a, key, its, eNs=None):
    """One cold batched pipeline: waveforms in memory -> B answer letters. eNs given = thinker only."""
    arm, p = split_key(key)
    T = {}
    sync(); t0 = time.perf_counter()
    info = {}
    if arm == 'noaudio':
        xs = [H.embed(H.noaudio_ids(it['q'])) for it in its]
        sync(); t1 = time.perf_counter()
        T.update(prompt_s=t1 - t0, encoder_s=0.0, select_s=0.0)
        lg, padf = fwd_batch(H, xs)
        toks = [x.shape[0] for x in xs]
    else:
        pids = [H.prompt_ids(it['q']) for it in its]
        pfs = [H.embed(x[0]) for x in pids]
        trs = [H.embed(x[1]) for x in pids]
        sync(); t1 = time.perf_counter()
        if eNs is None:
            mws = []
            for it in its:
                if arm == 'trunc':
                    mws.append(int(math.ceil((H.MAXPOS - it['P_max']) / H.tpw)))
                else:
                    mws.append(None)
            eNs, est = encode_cfg(H, [it['wav'] for it in its], mws, batched=True, seg=True, fe_dev=a.fe_dev,
                                  win_per_call=a.win_per_call, timed=True)
            info.update(fe_s=round(est['fe_s'], 5), tower_s=round(est['tower_s'], 5))
        sync(); t2 = time.perf_counter()
        T.update(prompt_s=t1 - t0, encoder_s=t2 - t1)
        if arm in ('full', 'trunc', 's1', 'dart'):
            seqs = []
            for it, pf, tr, eN in zip(its, pfs, trs, eNs):
                N = eN.shape[0]
                if arm == 'full':
                    au = eN
                elif arm == 'trunc':
                    au = eN[:int(min(N, H.MAXPOS - it['P_max']))]
                else:
                    K = H.budget(N, it['P_max'], LQ.POINTS[H.arch])['points'][p]['K']
                    idx = np.sort(np.argsort(H.prior(eN))[-K:]) if arm == 's1' else H.dart(eN, K)
                    au = eN[torch.from_numpy(idx).to(H.dev)]
                seqs.append(torch.cat([pf, au, tr], 0))
            sync(); t3 = time.perf_counter()
            T['select_s'] = t3 - t2
            lg, padf = fwd_batch(H, seqs)
            toks = [x.shape[0] for x in seqs]
        else:
            auds, meta = [], []
            for it, eN in zip(its, eNs):
                N = eN.shape[0]
                bp = H.budget(N, it['P_max'], LQ.POINTS[H.arch])['points'][p]
                K, mK = bp['K'], bp['mK_eff']
                if arm == 'fastv':
                    auds.append(eN)
                    meta.append((K, N, None, None))
                else:
                    sc = H.prior(eN)
                    idx1 = np.sort(np.argsort(sc)[-mK:])
                    auds.append(eN[torch.from_numpy(idx1).to(H.dev)])
                    meta.append((K, mK, sc, idx1))
            sync(); t3 = time.perf_counter()
            T['select_s'] = t3 - t2
            capx, cums, lens, padf = prefix_batch(H, pfs, auds, trs)
            sync(); tp = time.perf_counter()
            keeps = []
            for b, (K, n, sc, idx1) in enumerate(meta):
                s = pfs[b].shape[0]
                cum = cums[b]
                if arm == 'fastv':
                    sel = np.argsort(cum.sum(0))[-K:]
                else:
                    obs = LQ.MSA.pr(cum.sum(0))
                    prk = LQ.MSA.pr(sc[idx1])
                    conf = LQ.MSA.pr(cum.mean(0) / (cum.std(0) + 1e-8))
                    sel = np.argsort(conf * obs + (1 - conf) * prk)[-K:]
                keeps.append(H.keep_idx(s, sel, n, lens[b]))
            tf = time.perf_counter()
            del auds
            lg = replay_batch(H, capx, keeps)
            del capx
            sync(); tr_ = time.perf_counter()
            T.update(prefix_s=tp - t3, fuse_s=tf - tp, replay_s=tr_ - tf)
            toks = [len(k) for k in keeps]
            info['tok_prefix'] = lens
    sc4 = H.letter_scores(lg)
    sync(); t4 = time.perf_counter()
    T['thinker_s'] = t4 - t0 - T['prompt_s'] - T['encoder_s'] - T['select_s']
    T['wall_s'] = t4 - t0
    info.update({k: round(v, 5) for k, v in T.items()})
    info.update(pad_frac=round(1 - padf, 4), tok=toks)
    return sc4, info


def stage_t3(H, a, items, arms, out):
    Bs = [int(x) for x in a.Bs.split(',')]
    for key in arms:
        arm, p = split_key(key)
        feas = sorted([it for it in items if not infeasible(H, it, arm, p)], key=lambda it: it['N'])
        for it in items:
            bad = infeasible(H, it, arm, p)
            if bad:
                r = base_rec(H, it, key)
                r.update(type='t3_infeasible', **bad)
                out.w(r)
        if not feas:
            continue
        covered = False
        for B in Bs:
            if covered:
                break
            covered = B >= len(feas)
            batches = [feas[i:i + B] for i in range(0, len(feas), B)]
            try:                                   # warm-up: the first (shortest) batch, discarded
                run_batch(H, a, key, batches[0])
                cleanup()
            except torch.cuda.OutOfMemoryError:
                cleanup()
                out.w({'type': 't3_oom', 'arm': key, 'B': B, 'where': 'warmup'})
                log(f'[t3] {key} B={B}: OOM in warm-up; larger B skipped')
                hp, ht = H.prompt_ids(items[0]['q'])
                if not H.health(H.embed(hp), H.embed(ht)):
                    raise SystemExit('health check failed after OOM')
                break
            fp, og = foreign_pids(), other_gpus()
            oom = False
            for bi, bt in enumerate(batches):
                torch.cuda.reset_peak_memory_stats()
                try:
                    sc4, info = run_batch(H, a, key, bt)
                except torch.cuda.OutOfMemoryError:
                    cleanup()
                    out.w({'type': 't3_oom', 'arm': key, 'B': B, 'batch': bi, 'n': len(bt)})
                    oom = True
                    break
                recs = []
                for it, s4 in zip(bt, sc4):
                    r = LQ.rec_ok(s4, int(it['q']['answer_idx']))
                    r.update(base_rec(H, it, key))
                    recs.append(r)
                out.w({'type': 't3_batch', 'arm': key, 'B': B, 'batch': bi, 'n': len(bt), 'foreign_pids': fp, 'other_gpus': og,
                       'peak_mem_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 3), **info,
                       'items': recs})
                cleanup()
            log(f'[t3] {key} B={B} done{" (OOM)" if oom else ""}')
            if oom:
                break


def stage_maxb(H, a, items, arms, out):
    for key in arms:
        arm, p = split_key(key)
        feas = [it for it in items if not infeasible(H, it, arm, p)]
        if not feas:
            continue
        it = max(feas, key=lambda x: x['N'])
        eN = None
        if arm != 'noaudio':
            eN = make_fast_encode(H, a)(it['wav'])[0]
        ok, bad = 0, None
        B = 1

        def trial(B):
            torch.cuda.reset_peak_memory_stats()
            try:
                run_batch(H, a, key, [it] * B, eNs=None if eN is None else [eN] * B)
                pk = torch.cuda.max_memory_allocated() / 2 ** 30
                cleanup()
                return True, pk
            except torch.cuda.OutOfMemoryError:
                cleanup()
                return False, None
        while B <= a.maxb_cap:
            good, pk = trial(B)
            out.w({'type': 'maxb_trial', 'arm': key, 'B': B, 'ok': good, 'peak_mem_gb': pk,
                   'story_id': it['st']['story_id'], 'N': it['N']})
            if not good:
                bad = B
                break
            ok = B
            B *= 2
        if bad is not None:                    # bisect between ok and bad, at most 4 more trials
            lo, hi = ok, bad
            for _ in range(4):
                if hi - lo <= 1:
                    break
                mid = (lo + hi) // 2
                good, pk = trial(mid)
                out.w({'type': 'maxb_trial', 'arm': key, 'B': mid, 'ok': good, 'peak_mem_gb': pk,
                       'story_id': it['st']['story_id'], 'N': it['N']})
                lo, hi = (mid, hi) if good else (lo, mid)
            ok = lo
        out.w({'type': 'maxb', 'arm': key, 'max_B': ok, 'first_fail': bad, 'cap': a.maxb_cap,
               'story_id': it['st']['story_id'], 'N': it['N']})
        log(f'[maxb] {key}: max B {ok} (first fail {bad})')
        del eN
        cleanup()


# ----------------------------------------------------------------------------- equality smoke
def smoke(H, R, a, items, arms):
    """Plumbing and equality before any timed run: T3 B=1 and B=2, T2b and the fast encoder must give
    the letters of time_one on the first two stories."""
    points = LQ.POINTS[H.arch]
    its = items[:2]
    fast = make_fast_encode(H, a)
    rep = []
    for key in arms:
        arm, p = split_key(key)
        fe = [it for it in its if not infeasible(H, it, arm, p)]
        if not fe:
            continue
        ref = [LQ.time_one(H, R, a, it['st'], it['q'], it['wav'], arm, p, points, it['P_max']) for it in fe]
        orig = H.encode
        H.encode = fast
        try:
            t1 = [LQ.time_one(H, R, a, it['st'], it['q'], it['wav'], arm, p, points, it['P_max']) for it in fe]
        finally:
            H.encode = orig
        b1 = [run_batch(H, a, key, [it])[0][0] for it in fe]
        b2 = run_batch(H, a, key, fe)[0] if len(fe) > 1 else None
        for i, it in enumerate(fe):
            rs = np.array(ref[i]['sc'])
            d = {'arm': key, 'story': it['st']['story_id'], 'ref_pred': ref[i]['pred'],
                 't1_pred': t1[i]['pred'], 't1_dmax': float(np.abs(np.array(t1[i]['sc']) - rs).max()),
                 'b1_pred': int(np.argmax(b1[i])), 'b1_dmax': float(np.abs(b1[i] - rs).max())}
            if b2 is not None:
                d.update(b2_pred=int(np.argmax(b2[i])), b2_dmax=float(np.abs(b2[i] - rs).max()))
            rep.append(d)
            log('[smoke]', json.dumps(d))
        cleanup()
    return rep


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True, choices=['qwen2_5', 'qwen3'])
    ap.add_argument('--stages', default='sanity,t1enc,t1,t2b,t3,maxb')
    ap.add_argument('--arms', default='')
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--max_stories', type=int, default=0)
    ap.add_argument('--Bs', default='1,2,4,8,16,23')
    ap.add_argument('--maxb_cap', type=int, default=128)
    ap.add_argument('--fe_dev', default='cuda')
    ap.add_argument('--win_per_call', type=int, default=48)
    ap.add_argument('--data_root', default=os.path.join(os.environ.get('AA_DATA_ROOT', 'data'), 'longnat'))
    ap.add_argument('--prior_root', default=os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'longnat'))
    ap.add_argument('--out_root', default=os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'longnat_throughput'))
    ap.add_argument('--tag', default='main')
    a0 = ap.parse_args()
    # the Namespace the harness expects (longnat_qa defaults)
    a = argparse.Namespace(mode='throughput', arch=a0.arch, model_id='', data_root=a0.data_root,
                           out_root=a0.prior_root, prior_npy='', tag=a0.tag, arms='', points='', stories='',
                           max_stories=0, max_q=0, q_subset='time1', L=2, g_last=8, batch_tokens=65536,
                           vote_batch_tokens=65536, vote_win_s=60, random_draws=2, head_chunk=8, threads=16,
                           selftest_clip_s=75.0, stop_on='', fe_dev=a0.fe_dev, win_per_call=a0.win_per_call,
                           Bs=a0.Bs, maxb_cap=a0.maxb_cap, stride=a0.stride)
    odir = os.path.join(a0.out_root, a0.arch, a0.tag)
    os.makedirs(odir, exist_ok=True)
    own_dir(odir)
    log(f'longnat_throughput {a0.arch} stages={a0.stages} host={socket.gethostname()} '
        f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES", "")} phys={os.environ.get("AA_PHYS_GPU")} pid={os.getpid()}')
    H = LQ.Harness(a)
    H.gh = GatherHead(H.lm_head)
    H.thinker.lm_head = H.gh
    install_seg(H)
    R = LQ.Runner(H, a)
    items, info = build_subset(H, a)
    fill_N(H, a, items)
    arms = a0.arms.split(',') if a0.arms else ARMS[a0.arch]
    meta = LQ.run_meta(H, a, info, extra={
        'throughput_script': os.path.abspath(__file__), 'throughput_md5': md5(os.path.abspath(__file__)),
        'longnat_qa_md5': md5(LQ.__file__), 'arms': arms, 'stride': a0.stride,
        'subset': [{'story_id': it['st']['story_id'], 'qid': it['q']['qid'], 'N': it['N'], 'n_q': it['n_q'],
                    'duration_s': it['st']['duration_s'], 'P_max': it['P_max']} for it in items],
        'Bs': a0.Bs, 'fe_dev': a0.fe_dev, 'win_per_call': a0.win_per_call, 'stages': a0.stages,
        'phys_gpu': os.environ.get('AA_PHYS_GPU'), 'foreign_pids_at_start': foreign_pids(),
        'other_gpus_at_start': other_gpus(), 'cotenancy': os.environ.get('AA_COTENANCY', '')})
    LQ.atomic_json(meta, os.path.join(odir, f'meta_{socket.gethostname()}_{os.getpid()}.json'))
    log(f'subset: {len(items)} stories, N {min(it["N"] for it in items)}..{max(it["N"] for it in items)}')
    for stg in a0.stages.split(','):
        done = os.path.join(odir, f'{stg}.done')
        if os.path.exists(done):
            log(f'{stg}: done already')
            continue
        t0 = time.time()
        log(f'=== stage {stg}')
        if stg == 'smoke':
            rep = smoke(H, R, a, items, arms)
            LQ.atomic_json(rep, os.path.join(odir, 'smoke.json'))
        else:
            out = Out(os.path.join(odir, f'{stg}.jsonl'))
            if stg == 'sanity':
                stage_cold(H, R, a, items, arms, out, 'sanity')
            elif stg == 't1':
                orig = H.encode
                H.encode = make_fast_encode(H, a)
                try:
                    stage_cold(H, R, a, items, arms, out, 't1')
                finally:
                    H.encode = orig
            elif stg == 't1enc':
                stage_t1enc(H, a, items, out)
            elif stg == 't2b':
                stage_t2b(H, R, a, items, arms, out)
            elif stg == 't3':
                stage_t3(H, a, items, arms, out)
            elif stg == 'maxb':
                stage_maxb(H, a, items, arms, out)
            else:
                raise SystemExit(f'unknown stage {stg}')
            out.f.close()
        open(done, 'w').write(f'{LQ.now()} {time.time() - t0:.0f}s\n')
        log(f'=== stage {stg} finished in {time.time() - t0:.0f}s')
    log('all stages finished')


if __name__ == '__main__':
    main()
