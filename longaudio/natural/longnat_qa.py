#!/usr/bin/env python
"""LongNat QA: accuracy and end-to-end latency on natural 20-60 min recordings, in one table.

Modes
  selftest  one-time equivalence checks of this harness against the deployed code (code0818)
  acc       accuracy, per story, resumable, per-question JSONL (encoder cached per story)
  time      end-to-end latency per (question, arm) from the in-memory 16 kHz waveform, batch 1,
            nothing reused across questions or arms (the encoder runs again for every arm)

Deployed MC pipeline (code0818/msweep_ablation.py, md5 58667d5164bd649c0e12e980bead7ec5, arm
`stage12`): frozen universal ridge prior -> shortlist mK = r1*N -> layers 0..L-1 on the shortlist ->
PREC fusion of the observed text->audio attention with the prior -> cut to K = r2*N at layer L ->
replay layers L.. on the survivors. Every difference from that code is listed in DIFFS and written
into each run's meta.json.
"""
from __future__ import annotations
import os, sys, json, time, argparse, hashlib, math, gc, socket, platform, traceback, datetime

HOME = os.path.expanduser('~')
# The deployed modules this harness imports are the repository's copies in lib/, baselines/ and analysis/.
# The functions it calls in them run the same code as the August copies (code0818) it ran against;
# load_thinker differs only outside its Qwen branches.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _d in ('analysis', 'baselines', 'lib'):
    sys.path.insert(0, os.path.join(_REPO, _d))

import numpy as np
import torch
import soundfile as sf

from model_loader import load_thinker
from probe_learnability import ridge_pred, SYS
from ibm_baselines import uniform_pool
from model_loader import span          # evict_sonic.span in the August code, the same function
import early_cut_validate as ECV
import msweep_ablation as MSA
from msweep_mcq import LETTERS, build_seq
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

PRIOR_SHA1 = {'qwen2_5': 'cb521736b7cbadf8e89b9ac5c913d1eab56d4f19',
              'qwen3': '9585f0e8d2722c90ac872fe6c95ef1945beb46f6'}
DEPLOYED_MD5 = {'msweep_ablation.py': '738abdfd9443746c10b587c3e934f83a'}   # baselines/; the August file was 58667d51
# operating points (r1, r2): shortlist ratio, final keep ratio -- the paper's per-model points
POINTS = {'qwen2_5': {'cons': (0.85, 0.65), 'aggr': (0.50, 0.35)},
          'qwen3': {'cons': (0.85, 0.55), 'aggr': (0.65, 0.35)}}
TOK_PER_S = {'qwen2_5': 25, 'qwen3': 13}          # audio tokens per second of audio (exact)
MODEL_ENV = {'qwen2_5': ('AA_M3B', 'Qwen/Qwen2.5-Omni-3B'),
             'qwen3': ('AA_M30B', 'Qwen/Qwen3-Omni-30B-A3B-Instruct')}
CHUNK_S = 300                                      # encoder window (s)
MIN_TAIL_S = 1.0                                   # a final window shorter than this is dropped
VOTE_MIN_TOK = 64                                  # voting skips windows shorter than this
OOM_RUN_ABORT = 20                                 # consecutive OOMs that mean a poisoned allocator
NLET = 4
PRE_ARMS = ['pool', 'vad', 'random', 'dart', 's1', 's1cov']
S2_ARMS = ['s2prec', 's2obs', 's2prior']
ALL_ACC_ARMS = ['noaudio', 'full', 'trunc', 'vote', 'fastv', 'fastv8'] + PRE_ARMS + ['s2']
TIME_ARMS = ['noaudio', 'full', 'trunc', 'vote', 'fastv'] + PRE_ARMS + S2_ARMS

DIFFS = [
    "D1 Stage-2 (and FastV) attention rows are recomputed exactly inside the sdpa call for layers "
    "< L from the model's own post-norm, post-RoPE q and k, following eager_attention_forward (bf16 "
    "QK^T*scaling, causal mask, fp32 softmax cast to bf16, bf16 sum over the text rows, float64 "
    "accumulation over layers). Deployed: an eager forward with output_attentions=True, which "
    "materialises S x S per head and cannot run at 20k-47k tokens. Checked by selftest.",
    "D2 The Stage-2 prefix stops at layer L (a pre-hook raises) and keeps only layer L's input; "
    "deployed runs the whole eager forward and captures every layer. Replay is "
    "early_cut_validate.replay_from_L, unchanged.",
    "D3 All forwards (audio towers and thinker) run under sdpa; the deployed MC runs loaded the "
    "model with eager, which cannot hold 20k-47k tokens. With an all-ones mask the causal mask is "
    "None and sdpa runs is_causal; the replay over the sorted kept order is then causal over the "
    "kept tokens, as the sliced 4D eager mask is. Kernel rounding differs: letter logits move by "
    "a few bf16 ulps (selftest: 3B max .125, 30B max .5 on one letter, same argmax); every arm "
    "here runs sdpa, so comparisons within this table are unaffected.",
    "D4 lm_head is applied to the last position only; deployed computes every position's logits "
    "and reads [-1]. Identical last-position logits (selftest).",
    "D5 Audio is encoded in 300-s windows, each processed exactly as deployed build_seq processes a "
    "clip (same processor kwargs, same get_audio_features call); the windows' tokens are "
    "concatenated inside ONE audio span of the prompt. 3B: its processor itself truncates audio "
    "at 300 s, and its tower attends inside independent 2-s chunks (bit-exact: the same features "
    "give the same tokens), so a window differs from a hypothetical single call only through the "
    "Whisper feature extractor's per-call dynamic-range floor (log-mel clamped at the call's max "
    "- 8), which moves near-silent frames only (240 s split in two: mean cos .9987, the affected "
    "tokens have ~1% of the median RMS). 30B: its tower attends globally inside one call under "
    "sdpa/eager, so the window is a design choice (the longest deployed MCQ clips are ~5 min); "
    "selftest reports windowed vs single-call. A final window shorter than 1 s is dropped.",
    "D6 Prompt: the deployed build_seq text (system prompt, question, lettered options, "
    "instruction), rendered once with one audio placeholder and split there. Token ids equal the "
    "processor path (selftest).",
    "D7 Selectors run as GPU ports of the deployed numpy code (prior matmul in fp32 without TF32, "
    "uniform pool, RMS energy via a float64 cumsum, DART); s1:cov uses the deployed stratified rule "
    "vectorised in numpy. Selections are compared with the deployed functions in selftest.",
    "D8 Random draws use per-question seeds (sha1 of story, qid, point, draw) instead of one "
    "sequential stream; 2 draws in acc mode as deployed (score = mean), 1 in time mode.",
    "D9 Position budget per story: P_max = the story's longest prompt. mK is clamped to "
    "MAXPOS - P_max (recorded); K + P_max > MAXPOS makes every arm at that point INFEASIBLE_K; "
    "full-N arms (full, fastv, fastv8) are INFEASIBLE_N when N + P_max > MAXPOS. trunc keeps the "
    "first M = MAXPOS - P_max audio tokens and equals full when M >= N.",
    "D10 FastV main row = observed text-row attention over layers < L on the full N, cut to K at "
    "layer L, replay (FastV's own prune-and-continue, same rows as Stage-2). fastv8 = the "
    "deployed-parity reading (last 8 rows, fresh forward on the top-K).",
    "D11 acc mode batches same-length sequences of one question (the pre-thinker arms and fastv8 "
    "at one point; equal-length voting windows) up to --batch_tokens, falling back to batch 1 on "
    "OOM. time mode is batch 1 per arm except the voting windows, which the voting baseline "
    "batches itself.",
    "D12 NO-AUDIO = the same chat without the audio element.",
    "D13 s1:cov = asr_full_matrix._stratified(arange(N), prior, K): the prior's best token in each "
    "of K equal time bins over the whole recording (the ASR Stage-1 rule; MC Stage-2 keeps the "
    "deployed top-mK shortlist).",
    "D14 acc mode caches the encoder output per story; the Stage-2 prefix is shared by its three "
    "fusions; the FastV full-N prefix is shared by both points. time mode caches nothing.",
]


# ----------------------------------------------------------------------------- small utilities
def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def log(*a):
    print(f'[{now()}]', *a, flush=True)


def md5_file(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sha1_file(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def qseed(story, qid, point, draw):
    return int(hashlib.sha1(f'{story}|{qid}|{point}|{draw}'.encode()).hexdigest()[:15], 16)


def dur_bin(d):
    return '20-30' if d < 1800 else ('30-45' if d < 2700 else '45-60')


def atomic_json(obj, path):
    tmp = path + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def sync():
    torch.cuda.synchronize()


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


# verbatim copy of code0818/asr_full_matrix.py::_stratified (md5 a6b8ed46... on host A),
# used only as the selftest reference for the vectorised s1:cov below
def _stratified_ref(idx1, score, K):
    m = len(idx1)
    if K >= m:
        return np.asarray(idx1)
    edges = np.linspace(0, m, K + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            out.append(int(idx1[a + int(np.argmax(score[a:b]))]))
    if len(out) < K:                      # bins collapse when K approaches m; fill by score
        used = set(out)
        for j in np.argsort(score)[::-1]:
            v = int(idx1[j])
            if v not in used:
                out.append(v); used.add(v)
            if len(out) == K:
                break
    return np.array(sorted(out))


def stratified_all(sc, K):
    """_stratified(arange(N), sc, K) vectorised: first maximum of sc in each of K equal bins."""
    N = len(sc)
    if K >= N:
        return np.arange(N)
    edges = np.linspace(0, N, K + 1).astype(int)
    cnt = np.diff(edges)
    if np.any(cnt <= 0):                  # cannot happen for K < N; keep the reference semantics
        return _stratified_ref(np.arange(N), sc, K)
    mx = np.maximum.reduceat(sc, edges[:-1])
    binid = np.repeat(np.arange(K), cnt)
    hit = np.flatnonzero(sc == mx[binid])
    _, first = np.unique(binid[hit], return_index=True)
    return np.sort(hit[first])


# ----------------------------------------------------------------------------- attention tap
class _Stop(Exception):
    """Raised by the layer-L pre-hook: the layers past the cut must not run in the prefix."""


class Tap:
    """Exact text-row attention for layers < L, computed inside the sdpa call from the model's own
    q (post q_norm, post RoPE) and k, the way eager_attention_forward computes the weights."""

    def __init__(self):
        self.on = False
        self.watch = {}
        self.hc = 8

    def start(self, s, n, r0, want8=False):
        self.s, self.n, self.r0, self.want8 = s, n, r0, want8
        self.cum = None
        self.cum8 = None
        self.seen = []
        self.on = True

    @torch.no_grad()
    def rows(self, module, l, q, k):
        assert q.shape[0] == 1, 'the tap reads one sequence at a time'
        S, H = q.shape[2], q.shape[1]
        s, n, r0 = self.s, self.n, self.r0
        g = H // k.shape[1]
        kk = k if g == 1 else k[:, :, None, :, :].expand(1, k.shape[1], g, S, k.shape[3]).reshape(
            1, H, S, k.shape[3])                       # == repeat_kv
        qq = q[:, :, r0:, :]
        i = torch.arange(r0, S, device=q.device)[:, None]
        j = torch.arange(S, device=q.device)[None, :]
        future = j > i
        out = torch.empty(H, n, dtype=q.dtype, device=q.device)
        out8 = torch.zeros(n, dtype=torch.float32, device=q.device) if self.want8 else None
        for h0 in range(0, H, self.hc):
            w = torch.matmul(qq[:, h0:h0 + self.hc], kk[:, h0:h0 + self.hc].transpose(2, 3)) * module.scaling
            w = w.masked_fill(future, float('-inf'))
            p = torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
            del w
            out[h0:h0 + self.hc] = p[0, :, :, s:s + n].sum(dim=1)
            if out8 is not None:                       # deployed fastv: fp32 sum over heads & rows
                out8 += p[0, :, -8:, s:s + n].float().sum(dim=(0, 1))
            del p
        c = out.float().cpu().numpy().astype(np.float64)
        self.cum = c if self.cum is None else self.cum + c
        if out8 is not None:
            c8 = out8.cpu().numpy().astype(np.float64)
            self.cum8 = c8 if self.cum8 is None else self.cum8 + c8
        self.seen.append(l)


TAP = Tap()
_ORIG_SDPA = ALL_ATTENTION_FUNCTIONS['sdpa']


def _tapped_sdpa(module, query, key, value, attention_mask, **kw):
    if TAP.on:
        l = TAP.watch.get(id(module))
        if l is not None:
            TAP.rows(module, l, query, key)
    return _ORIG_SDPA(module, query, key, value, attention_mask, **kw)


ALL_ATTENTION_FUNCTIONS['sdpa'] = _tapped_sdpa


class LastOnly(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, h):
        return self.head(h[:, -1:, :])


def set_attn(model, impl):
    for m in model.modules():
        cfg = getattr(m, 'config', None)
        if cfg is not None and hasattr(cfg, '_attn_implementation'):
            try:
                cfg._attn_implementation = impl
            except Exception:
                pass


# ----------------------------------------------------------------------------- data
def load_manifest(root):
    for attempt in range(6):              # the builder may be rewriting the manifest right now
        try:
            m = json.load(open(os.path.join(root, 'manifest.json')))
            break
        except (json.JSONDecodeError, FileNotFoundError) as ex:
            if attempt == 5:
                raise
            log(f'manifest unreadable ({type(ex).__name__}); retrying in 30 s')
            time.sleep(30)
    if isinstance(m, dict) and 'stories' in m:
        st, info = m['stories'], {k: v for k, v in m.items() if k != 'stories'}
    elif isinstance(m, list):
        st, info = m, {}
    else:
        st, info = list(m.values()), {}
    if isinstance(st, dict):
        st = list(st.values())
    for s in st:
        s['story_id'] = str(s.get('story_id', s.get('article_id')))
        s['questions'] = sorted(s['questions'], key=lambda q: q['qid'])
    st = sorted(st, key=lambda s: s['story_id'])
    return st, info


def story_fp(st):
    """Fingerprint of what a story's results depend on: its audio and its question set."""
    qs = [(q['qid'], q['question'], list(q['options']), int(q['answer_idx']), bool(q.get('hard', False)))
          for q in st['questions']]
    return hashlib.sha1(json.dumps([st.get('sha256'), st.get('audio_path'), st.get('duration_s'), qs],
                                   sort_keys=True).encode()).hexdigest()[:16]


def write_progress(rdir, a, stories, sdir):
    """One-line progress counter the monitor reads: stories done / total, questions written."""
    nd = sum(1 for st in stories if os.path.exists(os.path.join(sdir, f"{st['story_id']}.done")))
    nq = 0
    for st in stories:
        p = os.path.join(sdir, f"{st['story_id']}.jsonl")
        if os.path.exists(p):
            nq += sum(1 for line in open(p) if '"type": "q"' in line or '"type": "tq"' in line)
    tot_q = sum(len(q_subset(st['questions'], a.q_subset)) for st in stories)
    txt = f'{now()} stories {nd}/{len(stories)} records {nq} (questions in subset {tot_q})\n'
    with open(os.path.join(rdir, 'PROGRESS'), 'w') as f:
        f.write(txt)


def q_subset(qs, rule):
    if rule == 'all':
        return qs
    if rule == 'even':
        return qs[0::2]
    if rule == 'time2':
        return [qs[i] for i in (0, 2) if i < len(qs)]
    if rule == 'time1':
        return qs[:1]
    raise ValueError(rule)


def load_wav(root, st):
    w, sr = sf.read(os.path.join(root, st['audio_path']), dtype='float32')
    if w.ndim > 1:
        w = w.mean(1)
    if sr != 16000:
        raise SystemExit(f"{st['story_id']}: sample rate {sr} != 16000")
    return np.ascontiguousarray(w, dtype=np.float32)


# ----------------------------------------------------------------------------- the harness
class Harness:
    def __init__(self, a):
        self.a = a
        self.arch = a.arch
        self.dev = 'cuda'
        self.L = a.L
        torch.backends.cuda.matmul.allow_tf32 = False
        if a.threads > 0:
            torch.set_num_threads(a.threads)
        env, dflt = MODEL_ENV[a.arch]
        self.model_id = a.model_id or os.environ.get(env, dflt)
        t0 = time.time()
        self.proc, self.thinker, self.audio_tok = load_thinker(self.model_id, a.arch, self.dev, attn='sdpa')
        log(f'loaded {self.model_id} ({a.arch}) in {time.time() - t0:.0f}s')
        self.core, self.layers, self.norm, self.lm_head = ECV.get_core(self.thinker)
        self.thinker.lm_head = LastOnly(self.lm_head)
        self.emb = self.thinker.get_input_embeddings()
        self.dtype = next(self.thinker.parameters()).dtype
        tcfg = getattr(self.thinker.config, 'text_config', self.thinker.config)
        self.MAXPOS = int(tcfg.max_position_embeddings)
        self.fe = self.proc.feature_extractor
        self.tps = TOK_PER_S[a.arch]
        self.tpw = self.tps * CHUNK_S
        TAP.watch = {id(self.layers[l].self_attn): l for l in range(self.L)}
        TAP.hc = a.head_chunk
        tok = self.proc.tokenizer
        self.cids = {}
        for Lt in LETTERS[:NLET]:
            cand = [tok.encode(x, add_special_tokens=False) for x in (Lt, ' ' + Lt)]
            self.cids[Lt] = [c[0] for c in cand if len(c) == 1]
        self.cid_all = sorted({t for v in self.cids.values() for t in v})
        self.cid_pos = {Lt: [self.cid_all.index(t) for t in self.cids[Lt]] for Lt in LETTERS[:NLET]}
        # frozen universal prior
        pp = a.prior_npy or os.path.join(a.out_root, 'priors', f'universal_prior_{a.arch}_audio.npy')
        if not os.path.basename(pp).startswith(f'universal_prior_{a.arch}'):
            raise SystemExit(f'[prior] {pp} is not a {a.arch} prior')
        self.prior_path = pp
        self.prior_sha1 = sha1_file(pp)
        if self.prior_sha1 != PRIOR_SHA1[a.arch]:
            raise SystemExit(f'[prior] sha1 {self.prior_sha1} != frozen {PRIOR_SHA1[a.arch]}')
        self.w = np.load(pp)
        self.w_t = torch.tensor(self.w, dtype=torch.float32, device=self.dev)
        self.idle_mem = torch.cuda.memory_allocated()
        self.dummy_audio = np.zeros(16000, dtype=np.float32)

    # ---------------------------------------------------------------- prompt
    def qtext(self, q):
        optstr = '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(q['options']))
        return f"{q['question']}\n{optstr}\nAnswer with the letter of the correct option."

    def chat(self, q, audio=True):
        user = ([{'type': 'audio', 'audio': self.dummy_audio}] if audio else []) + \
               [{'type': 'text', 'text': self.qtext(q)}]
        conv = [{'role': 'system', 'content': [{'type': 'text', 'text': SYS}]},
                {'role': 'user', 'content': user}]
        return self.proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)

    def prompt_ids(self, q):
        ids = self.proc.tokenizer(self.chat(q), return_tensors='pt')['input_ids'][0]
        pos = (ids == self.audio_tok).nonzero(as_tuple=True)[0]
        if len(pos) != 1:
            raise RuntimeError(f'expected one audio placeholder, found {len(pos)}')
        s = int(pos[0])
        return ids[:s], ids[s + 1:]

    def noaudio_ids(self, q):
        return self.proc.tokenizer(self.chat(q, audio=False), return_tensors='pt')['input_ids'][0]

    @torch.no_grad()
    def embed(self, ids):
        return self.emb(ids.to(self.dev))

    # ---------------------------------------------------------------- encoder
    def features(self, seg):
        if self.arch == 'qwen3':
            f = self.fe(seg, sampling_rate=16000, padding=True, return_attention_mask=True,
                        truncation=False, max_length=max(len(seg), 16000), return_tensors='pt')
        else:
            f = self.fe(seg, sampling_rate=16000, padding='max_length', return_attention_mask=True,
                        return_tensors='pt')
        return f['input_features'], f['attention_mask']

    @torch.no_grad()
    def tower(self, x, m):
        x = x.to(self.dev)
        m = m.to(self.dev)
        if self.arch == 'qwen3':
            x = x.to(torch.bfloat16)
        e = self.thinker.get_audio_features(x, feature_attention_mask=m)
        if e.dim() == 3:
            e = e.reshape(-1, e.shape[-1])
        return e

    def windows(self, nsamp, max_windows=None):
        step = CHUNK_S * 16000
        out = []
        for s0 in range(0, nsamp, step):
            seg_len = min(step, nsamp - s0)
            if seg_len < MIN_TAIL_S * 16000:
                break
            if max_windows is not None and len(out) >= max_windows:
                break
            out.append((s0, s0 + seg_len))
        return out

    @torch.no_grad()
    def encode(self, wav, max_windows=None, timed=False):
        fe_s = tw_s = 0.0
        outs = []
        wins = self.windows(len(wav), max_windows)
        for (a0, b0) in wins:
            t0 = time.perf_counter()
            x, m = self.features(wav[a0:b0])
            t1 = time.perf_counter()
            outs.append(self.tower(x, m))
            if timed:
                sync()
            tw_s += time.perf_counter() - t1
            fe_s += t1 - t0
        eN = torch.cat(outs, 0) if len(outs) > 1 else outs[0]
        return eN, {'fe_s': fe_s, 'tower_s': tw_s, 'n_windows': len(wins),
                    'enc_samples': wins[-1][1] if wins else 0}

    # ---------------------------------------------------------------- selectors (GPU ports)
    @torch.no_grad()
    def prior(self, eN):
        X = eN.float()
        Xb = torch.cat([X, torch.ones(X.shape[0], 1, device=X.device)], 1)
        return (Xb @ self.w_t).cpu().numpy()

    @torch.no_grad()
    def energy(self, wav, N):
        """msweep_ablation.energy_score, vectorised on the GPU in float64."""
        Lw = len(wav)
        w = torch.from_numpy(wav).to(self.dev).double()
        c = torch.zeros(Lw + 1, dtype=torch.float64, device=self.dev)
        c[1:] = torch.cumsum(w * w, 0)
        a0 = (np.arange(N) * Lw / N).astype(np.int64)
        b0 = ((np.arange(N) + 1) * Lw / N).astype(np.int64)
        at = torch.from_numpy(a0).to(self.dev)
        bt = torch.from_numpy(b0).to(self.dev)
        cnt = (bt - at).double()
        mean = (c[bt] - c[at]) / cnt.clamp(min=1)
        rms = torch.sqrt(mean + 1e-12)
        rms = torch.where(bt > at, rms, torch.zeros_like(rms))
        return rms.float().cpu().numpy()

    @torch.no_grad()
    def dart(self, eN, K, npiv=8):
        """msweep_ablation._dart (paper defaults: 8 pivots by largest L1 norm), fp32 on the GPU."""
        ef = eN.float()
        N = ef.shape[0]
        if K >= N:
            return np.arange(N)
        X = ef / (torch.linalg.norm(ef, dim=1, keepdim=True) + 1e-9)
        npiv = min(npiv, max(1, N // 2))
        piv = torch.argsort(ef.abs().sum(1))[-npiv:]
        sim = (X @ X[piv].T).max(dim=1).values
        sim[piv] = float('-inf')
        sel = torch.topk(sim, K, largest=False, sorted=False).indices
        return np.sort(sel.cpu().numpy())

    @torch.no_grad()
    def pool(self, eN, K):
        """ibm_baselines.uniform_pool(enc, K).to(enc.dtype): fp32 segment means, cast to bf16."""
        N, d = eN.shape
        bounds = np.linspace(0, N, K + 1).round().astype(int)
        a0 = bounds[:-1]
        b0 = np.maximum(bounds[:-1] + 1, bounds[1:])
        contiguous = a0[0] == 0 and b0[-1] == N and np.all(a0[1:] == b0[:-1])
        if not contiguous:
            return uniform_pool(eN, K).to(eN.dtype)
        lens = torch.from_numpy(b0 - a0).to(self.dev)
        seg = torch.repeat_interleave(torch.arange(K, device=self.dev), lens)
        sums = torch.zeros(K, d, dtype=torch.float32, device=self.dev).index_add_(0, seg, eN.float())
        return (sums / lens[:, None].float()).to(eN.dtype)

    # ---------------------------------------------------------------- thinker
    @torch.no_grad()
    def fwd(self, seqs):
        x = torch.stack(seqs, 0) if len(seqs) > 1 else seqs[0].unsqueeze(0)
        am = torch.ones(x.shape[:2], dtype=torch.long, device=self.dev)
        out = self.thinker(inputs_embeds=x, attention_mask=am, use_cache=False, return_dict=True)
        return out.logits[:, -1]

    def letter_scores(self, lg):
        """Deployed choice scores: max over the 'L' / ' L' token logits, as Python floats."""
        sub = lg[..., self.cid_all].float().cpu().numpy()
        sub = sub.reshape(-1, len(self.cid_all))
        return np.array([[max(r[j] for j in self.cid_pos[Lt]) for Lt in LETTERS[:NLET]] for r in sub],
                        dtype=np.float64)

    @torch.no_grad()
    def prefix(self, pf, audio, tr, want8=False):
        s, n, t = pf.shape[0], audio.shape[0], tr.shape[0]
        S = s + n + t
        seq = torch.cat([pf, audio, tr], 0).unsqueeze(0)
        am = torch.ones((1, S), dtype=torch.long, device=self.dev)
        cap = {}

        def hook(mod, args, kwargs):
            cap['x'] = (args, kwargs)
            raise _Stop

        h = self.layers[self.L].register_forward_pre_hook(hook, with_kwargs=True)
        TAP.start(s, n, s + n, want8)
        try:
            self.thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, return_dict=True)
        except _Stop:
            pass
        finally:
            h.remove()
            TAP.on = False
        if TAP.seen != list(range(self.L)) or 'x' not in cap:
            raise RuntimeError(f'tap saw layers {TAP.seen}, expected 0..{self.L - 1}')
        return cap['x'], TAP.cum, TAP.cum8, S

    @torch.no_grad()
    def replay(self, capx, keep, S):
        args, kw = capx
        return ECV.replay_from_L(self.layers, self.norm, self.lm_head, args, kw, self.L, keep, S, 1)[-1]

    @staticmethod
    def keep_idx(s, sel, mK, S):
        return sorted(list(range(s)) + [s + int(j) for j in sel] + list(range(s + mK, S)))

    def health(self, pf, tr):
        try:
            self.fwd([torch.cat([pf, tr], 0)])
            sync()
            return True
        except Exception as ex:
            log(f'health check failed: {str(ex)[:200]}')
            return False

    # ---------------------------------------------------------------- budget per story
    def budget(self, N, P_max, arch_points):
        M = int(min(N, self.MAXPOS - P_max))
        info = {'N': int(N), 'P_max': int(P_max), 'MAXPOS': self.MAXPOS,
                'full_ok': bool(N + P_max <= self.MAXPOS), 'M_trunc': M, 'points': {}}
        for p, (r1, r2) in arch_points.items():
            K = max(1, int(N * r2))
            mK = min(N, max(K, int(N * r1)))
            ok = K + P_max <= self.MAXPOS
            mK_eff = max(K, min(mK, self.MAXPOS - P_max)) if ok else None
            info['points'][p] = {'r1': r1, 'r2': r2, 'K': K, 'mK': mK, 'mK_eff': mK_eff,
                                 'clamped': bool(ok and mK_eff < mK), 'feasible': bool(ok),
                                 'm_eff': (mK_eff / K) if ok else None}
        return info


def rec_ok(sc4, ans, **extra):
    p = np.exp(sc4 - sc4.max())
    p = p / p.sum()
    pred = int(p.argmax())
    o = np.sort(sc4)[::-1]
    d = {'status': 'ok', 'pred': pred, 'correct': int(pred == ans),
         'sc': [float(x) for x in sc4], 'margin': float(o[0] - o[1])}
    d.update(extra)
    return d


# ----------------------------------------------------------------------------- acc mode
class Runner:
    def __init__(self, H, a):
        self.H = H
        self.a = a
        self.n_oom_run = 0
        self.n_oom = 0
        self.n_err = 0
        self.fail_counts = {}

    def oom(self, where, pf, tr):
        self.n_oom += 1
        self.n_oom_run += 1
        self.fail_counts[where] = self.fail_counts.get(where, 0) + 1
        log(f'  OOM in {where} [{self.n_oom} total, {self.n_oom_run} in a row]')
        cleanup()
        if self.n_oom_run >= OOM_RUN_ABORT:
            raise SystemExit(f'aborting: {self.n_oom_run} consecutive OOMs -- allocator poisoned')
        if not self.H.health(pf, tr):
            raise SystemExit('aborting: health-check forward failed after an OOM')

    def ok(self):
        self.n_oom_run = 0


def run_acc(H, a):
    stories, info = load_manifest(a.data_root)
    if a.stories:
        want = set(a.stories.split(','))
        stories = [s for s in stories if s['story_id'] in want]
    if a.max_stories:
        stories = stories[:a.max_stories]
    arms = set(a.arms.split(',')) if a.arms else set(ALL_ACC_ARMS)
    bad = arms - set(ALL_ACC_ARMS)
    if bad:
        raise SystemExit(f'unknown arms {bad}')
    points = {p: POINTS[a.arch][p] for p in (a.points.split(',') if a.points else POINTS[a.arch])}
    rdir = os.path.join(a.out_root, a.arch, f'acc_{a.tag}')
    sdir = os.path.join(rdir, 'stories')
    cdir = os.path.join(rdir, 'claims')
    os.makedirs(sdir, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    meta = run_meta(H, a, info, extra={'arms': sorted(arms), 'points': points, 'q_subset': a.q_subset,
                                       'n_stories_manifest': len(stories)})
    mpath = os.path.join(rdir, f'meta_{socket.gethostname()}_{os.getpid()}.json')
    atomic_json(meta, mpath)
    R = Runner(H, a)
    host = socket.gethostname()
    n_done = 0
    for si, st in enumerate(stories):
        sid = st['story_id']
        done_p = os.path.join(sdir, f'{sid}.done')
        fp = story_fp(st)
        if os.path.exists(done_p):
            dn = open(done_p).read().split()
            if dn[:1] == [fp] and (len(dn) < 2 or dn[1] in (a.q_subset, 'all')):
                n_done += 1
                continue
            if dn[:1] != [fp]:
                os.remove(done_p)         # stale: the story changed after it was run
        if a.stop_on and os.path.exists(a.stop_on):
            log(f'{a.stop_on} exists: stopping before story {sid} (the queue moves on)')
            break
        if not claim(cdir, sid, host):
            continue
        try:
            run_story_acc(H, R, a, st, arms, points, sdir, lambda: write_progress(rdir, a, stories, sdir))
            open(done_p, 'w').write(f'{fp} {a.q_subset} {now()}\n')
            n_done += 1
        finally:
            release(cdir, sid, host)
        write_progress(rdir, a, stories, sdir)
        log(f'[{a.arch} acc_{a.tag}] stories done {n_done}/{len(stories)} '
            f'(oom {R.n_oom}, err {R.n_err})')
    meta['finished'] = now()
    meta['fail_counts'] = R.fail_counts
    meta['n_oom'] = R.n_oom
    meta['n_err'] = R.n_err
    atomic_json(meta, mpath)
    log(f'acc_{a.tag} finished: {n_done}/{len(stories)} stories done')


def claim(cdir, sid, host):
    p = os.path.join(cdir, f'{sid}.claim')
    me = {'host': host, 'pid': os.getpid(), 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES', ''), 't': now()}
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps(me).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                c = json.load(open(p))
            except Exception:
                return False
            if c.get('host') == host and not pid_alive(int(c.get('pid', -1))):
                log(f'  stale claim on {sid} (pid {c.get("pid")} dead); taking over')
                try:
                    os.remove(p)
                except FileNotFoundError:
                    pass
                continue
            return False
    return False


def release(cdir, sid, host):
    p = os.path.join(cdir, f'{sid}.claim')
    try:
        c = json.load(open(p))
        if c.get('host') == host and int(c.get('pid', -1)) == os.getpid():
            os.remove(p)
    except Exception:
        pass


def batched_fwd(H, R, seqs, bt, where, pf, tr):
    """Forward same-length sequences in stacks of at most bt tokens; batch 1 on OOM."""
    out = [None] * len(seqs)
    S = seqs[0].shape[0]
    bs = max(1, bt // S) if bt > 0 else 1
    i = 0
    while i < len(seqs):
        j = min(len(seqs), i + bs)
        try:
            lg = H.fwd(seqs[i:j])
            sc = H.letter_scores(lg)
            for k in range(j - i):
                out[i + k] = sc[k]
            del lg
            i = j
        except torch.cuda.OutOfMemoryError:
            if bs > 1:
                log(f'  OOM at batch {bs} x {S} in {where}; falling back to batch 1')
                cleanup()
                bs = 1
                continue
            raise
    return out


def run_story_acc(H, R, a, st, arms, points, sdir, prog=lambda: None):
    sid = st['story_id']
    t_story = time.time()
    qs = q_subset(st['questions'], a.q_subset)
    if a.max_q:
        qs = qs[:a.max_q]
    path = os.path.join(sdir, f'{sid}.jsonl')
    done_q = set()
    fp = story_fp(st)
    if os.path.exists(path):
        recs = []
        for line in open(path):
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
        fps = {r.get('fp') for r in recs if r.get('type') == 'story'}
        if fps and fps != {fp}:          # the builder changed this story's audio or questions
            os.replace(path, path + f'.stale_{int(time.time())}')
            log(f'  {sid}: story fingerprint changed; old results moved aside')
            recs = []
        done_q = {r['qid'] for r in recs if r.get('type') == 'q'}
    todo = [q for q in qs if q['qid'] not in done_q]
    if not todo:
        return
    wav = load_wav(a.data_root, st)
    t0 = time.time()
    eN, enc = H.encode(wav, timed=True)
    wav_enc = wav[:enc['enc_samples']]
    N = int(eN.shape[0])
    enc_s = time.time() - t0
    # P_max is taken over ALL of the story's questions, so budgets and clamps do not depend on
    # which question subset a run evaluates (acc/time, all/even)
    prompts = {q['qid']: H.prompt_ids(q) for q in st['questions']}
    s_len = {len(v[0]) for v in prompts.values()}
    if len(s_len) != 1:
        raise RuntimeError(f'{sid}: prefix length differs across questions {s_len}')
    P_max = max(len(pf) + len(tr) for pf, tr in prompts.values())
    B = H.budget(N, P_max, points)
    sc = H.prior(eN)
    energy = H.energy(wav_enc, N) if 'vad' in arms else None
    smeta = {'type': 'story', 'story_id': sid, 'fp': story_fp(st), 'duration_s': st['duration_s'],
             'bin': dur_bin(st['duration_s']),
             'n_q_total': len(st['questions']), 'n_q_subset': len(qs), 'enc': enc, 'enc_wall_s': enc_s,
             'tok_per_min': N / (enc['enc_samples'] / 16000 / 60), 'budget': B, 't': now(),
             'host': socket.gethostname(), 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES', '')}
    log(f"story {sid} {st['duration_s'] / 60:.1f} min N={N} P_max={P_max} full_ok={B['full_ok']} "
        f"M={B['M_trunc']} " + ' '.join(f"{p}:K={v['K']} mK={v['mK_eff']}{'(clamped)' if v['clamped'] else ''}"
                                         f"{'' if v['feasible'] else ' INFEASIBLE_K'}" for p, v in B['points'].items())
        + f" enc {enc['fe_s']:.1f}+{enc['tower_s']:.1f}s; {len(todo)}/{len(qs)} q to do")
    with open(path, 'a') as fo:
        fo.write(json.dumps(smeta) + '\n')
        fo.flush()
        for q in todo:
            rec = run_question_acc(H, R, a, st, q, prompts[q['qid']], eN, sc, energy, B, arms, points)
            fo.write(json.dumps(rec) + '\n')
            fo.flush()
            prog()
    del eN
    cleanup()
    log(f'story {sid} done in {time.time() - t_story:.0f}s')


def run_question_acc(H, R, a, st, q, pids, eN, sc, energy, B, arms, points):
    sid, qid, ans = st['story_id'], q['qid'], int(q['answer_idx'])
    N = eN.shape[0]
    pf_ids, tr_ids = pids
    pf, tr = H.embed(pf_ids), H.embed(tr_ids)
    s, t = pf.shape[0], tr.shape[0]
    P = s + t
    res = {}
    tm = {}
    bt = a.batch_tokens
    full_ok = B['full_ok']

    def group_keys(name):
        """The arm keys a work unit produces (so a failed unit marks every arm it owed)."""
        if name.startswith('pre@'):
            p = name[4:]
            ks = [x + '@' + p for x in PRE_ARMS if x in arms]
            if 'fastv8' in arms and full_ok:
                ks.append('fastv8@' + p)
            return ks
        if name.startswith('s2@'):
            return [x + name[2:] for x in S2_ARMS]
        if name == 'fastv_prefix':
            return [f'{x}@{p}' for p in points for x in ('fastv', 'fastv8') if x in arms]
        return [name]

    def run(name, fn):
        t0 = time.time()
        try:
            fn()
            R.ok()
        except torch.cuda.OutOfMemoryError:
            res.setdefault('_oom', []).append(name)
            for k in group_keys(name):
                res.setdefault(k, {'status': 'OOM'})
            R.oom(name, pf, tr)
        except SystemExit:
            raise
        except Exception as ex:
            R.n_err += 1
            R.fail_counts[f'ERR:{name}'] = R.fail_counts.get(f'ERR:{name}', 0) + 1
            res.setdefault('_err', []).append(f'{name}: {type(ex).__name__}: {str(ex)[:300]}')
            for k in group_keys(name):
                res.setdefault(k, {'status': 'ERR'})
            log(f'  ERR {sid}/{qid} {name}: {type(ex).__name__}: {str(ex)[:300]}')
            traceback.print_exc()
            cleanup()
        sync()
        tm[name] = round(time.time() - t0, 3)

    # ---- references without a budget
    if 'noaudio' in arms:
        def f_noaudio():
            ids = H.noaudio_ids(q)
            res['noaudio'] = rec_ok(H.letter_scores(H.fwd([H.embed(ids)]))[0], ans, tok=int(len(ids)))
        run('noaudio', f_noaudio)

    if 'full' in arms:
        if full_ok:
            def f_full():
                res['full'] = rec_ok(H.letter_scores(H.fwd([torch.cat([pf, eN, tr], 0)]))[0], ans, tok=N + P)
            run('full', f_full)
        else:
            res['full'] = {'status': 'INFEASIBLE_N', 'tok': N + P}
    if 'trunc' in arms:
        M = B['M_trunc']
        if M >= N:
            res['trunc'] = {'status': 'same_as_full', 'M': M, 'tok': N + P}
        elif M < 1:
            res['trunc'] = {'status': 'INFEASIBLE_K', 'M': M}
        else:
            def f_trunc():
                res['trunc'] = rec_ok(H.letter_scores(H.fwd([torch.cat([pf, eN[:M], tr], 0)]))[0], ans,
                                      tok=M + P, M=M, covered_s=M / H.tps)
            run('trunc', f_trunc)
    if 'vote' in arms:
        def f_vote():
            W = H.tps * a.vote_win_s
            wins = [(w0, min(w0 + W, N)) for w0 in range(0, N, W)]
            wins = [w for w in wins if w[1] - w[0] >= VOTE_MIN_TOK]
            groups = {}
            for wi, (w0, w1) in enumerate(wins):
                groups.setdefault(w1 - w0, []).append(wi)
            scs = [None] * len(wins)
            for ln, idxs in groups.items():
                seqs = [torch.cat([pf, eN[wins[wi][0]:wins[wi][1]], tr], 0) for wi in idxs]
                out = batched_fwd(H, R, seqs, bt, 'vote', pf, tr)
                for wi, sc4 in zip(idxs, out):
                    scs[wi] = sc4
            margins = []
            for sc4 in scs:
                o = np.sort(sc4)[::-1]
                margins.append(o[0] - o[1])
            best = int(np.argmax(margins))
            res['vote'] = rec_ok(scs[best], ans, win=best, n_win=len(wins), nfwd=len(wins),
                                 tok=int(sum(w1 - w0 for w0, w1 in wins) + P * len(wins)), W=W,
                                 win_preds=[int(np.argmax(x)) for x in scs])
        run('vote', f_vote)

    # ---- FastV over the full N (only where N fits), prefix shared by both points
    fv = {}
    want_fv = ('fastv' in arms or 'fastv8' in arms)
    if want_fv and full_ok:
        def f_fvprefix():
            capx, cum, cum8, S = H.prefix(pf, eN, tr, want8=('fastv8' in arms))
            fv.update(capx=capx, obs=cum.sum(0), cum8=cum8, S=S)
        run('fastv_prefix', f_fvprefix)
    elif want_fv:
        for p in points:
            for nm in ('fastv', 'fastv8'):
                if nm in arms:
                    res[f'{nm}@{p}'] = {'status': 'INFEASIBLE_N'}

    for p, (r1, r2) in points.items():
        bp = B['points'][p]
        K, mK = bp['K'], bp['mK_eff']
        tagp = f'@{p}'
        if not bp['feasible']:
            for nm in PRE_ARMS + S2_ARMS + ['fastv', 'fastv8']:
                base = 's2' if nm in S2_ARMS else nm
                if base in arms:
                    res[nm + tagp] = {'status': 'INFEASIBLE_K', 'K': K}
            continue
        # FastV (replay from L on the full-N prefix)
        if 'fastv' in arms and full_ok and 'capx' in fv:
            def f_fastv():
                sel = np.argsort(fv['obs'])[-K:]
                keep = H.keep_idx(s, sel, N, fv['S'])
                lg = H.replay(fv['capx'], keep, fv['S'])
                res['fastv' + tagp] = rec_ok(H.letter_scores(lg)[0], ans, tok=K + P, tok_prefix=N + P)
            run('fastv' + tagp, f_fastv)
        # pre-thinker arms (and fastv8) at K: one stacked forward
        pre = [x for x in PRE_ARMS if x in arms]
        if pre or ('fastv8' in arms and full_ok and fv.get('cum8') is not None):
            def f_pre():
                names, seqs = [], []
                if 'pool' in pre:
                    names.append(('pool', None)); seqs.append(torch.cat([pf, H.pool(eN, K), tr], 0))
                sels = {}
                if 'vad' in pre:
                    sels['vad'] = np.sort(np.argsort(energy)[-K:])
                if 'random' in pre:
                    for d in range(a.random_draws):
                        sels[f'random#{d}'] = np.sort(np.random.default_rng(qseed(sid, qid, p, d)).permutation(N)[:K])
                if 'dart' in pre:
                    sels['dart'] = H.dart(eN, K)
                if 's1' in pre:
                    sels['s1'] = np.sort(np.argsort(sc)[-K:])
                if 's1cov' in pre:
                    sels['s1cov'] = stratified_all(sc, K)
                if 'fastv8' in arms and full_ok and fv.get('cum8') is not None:
                    sels['fastv8'] = np.sort(np.argsort(fv['cum8'])[-K:])
                for nm, idx in sels.items():
                    names.append((nm, idx))
                    seqs.append(torch.cat([pf, eN[torch.from_numpy(idx).to(H.dev)], tr], 0))
                out = batched_fwd(H, R, seqs, bt, 'pre' + tagp, pf, tr)
                rnd = []
                for (nm, idx), sc4 in zip(names, out):
                    if nm.startswith('random#'):
                        rnd.append(rec_ok(sc4, ans))
                    else:
                        res[nm + tagp] = rec_ok(sc4, ans, tok=K + P)
                if rnd:
                    res['random' + tagp] = {'status': 'ok', 'correct': float(np.mean([r['correct'] for r in rnd])),
                                            'pred': rnd[0]['pred'], 'draws': rnd, 'tok': K + P}
            run('pre' + tagp, f_pre)
        # Stage-2 (ours): shortlist -> prefix to L -> three fusions -> replay
        if 's2' in arms:
            def f_s2():
                idx1 = np.sort(np.argsort(sc)[-mK:])
                capx, cum, _, S = H.prefix(pf, eN[torch.from_numpy(idx1).to(H.dev)], tr)
                obs = MSA.pr(cum.sum(0))
                conf = MSA.pr(cum.mean(0) / (cum.std(0) + 1e-8))
                prk = MSA.pr(sc[idx1])
                score = conf * obs + (1 - conf) * prk
                for nm, v in (('s2prec', score), ('s2obs', obs), ('s2prior', prk)):
                    ssel = np.argsort(v)[-K:]
                    lg = H.replay(capx, H.keep_idx(s, ssel, mK, S), S)
                    res[nm + tagp] = rec_ok(H.letter_scores(lg)[0], ans, tok=K + P, tok_prefix=mK + P,
                                            n_from_s1=int(np.isin(idx1[ssel], np.argsort(sc)[-K:]).sum()))
                del capx
            run('s2' + tagp, f_s2)
    fv.clear()
    rec = {'type': 'q', 'story_id': sid, 'qid': qid, 'hard': bool(q.get('hard', False)), 'answer_idx': ans,
           'duration_s': st['duration_s'], 'bin': dur_bin(st['duration_s']), 'N': int(N), 'P': int(P),
           'P_max': B['P_max'], 's': int(s), 'arms': {k: v for k, v in res.items() if not k.startswith('_')},
           'oom': res.get('_oom', []), 'err': res.get('_err', []), 't_arm': tm, 't': now()}
    ok_arms = {k: v.get('correct') for k, v in rec['arms'].items() if v.get('status') == 'ok'}
    log(f"  {sid}/{qid} " + ' '.join(f'{k}={v:g}' for k, v in sorted(ok_arms.items())) +
        f" | {sum(tm.values()):.1f}s")
    return rec


# ----------------------------------------------------------------------------- time mode
def run_time(H, a):
    stories, info = load_manifest(a.data_root)
    if a.stories:
        want = set(a.stories.split(','))
        stories = [s for s in stories if s['story_id'] in want]
    if a.max_stories:
        stories = stories[:a.max_stories]
    arms = a.arms.split(',') if a.arms else list(TIME_ARMS)
    points = {p: POINTS[a.arch][p] for p in (a.points.split(',') if a.points else POINTS[a.arch])}
    rdir = os.path.join(a.out_root, a.arch, f'time_{a.tag}')
    sdir = os.path.join(rdir, 'stories')
    os.makedirs(sdir, exist_ok=True)
    gname = torch.cuda.get_device_name(0)
    meta = run_meta(H, a, info, extra={'arms': arms, 'points': points, 'q_subset': a.q_subset,
                                       'timing': 'cold per (question, arm): prompt tokenisation, feature '
                                                 'extraction, audio tower, selection, thinker prefill to '
                                                 'the answer letter; nothing cached across questions or '
                                                 'arms; weights resident and CUDA warmed by discarded runs; '
                                                 'torch.cuda.synchronize at every stage boundary; batch 1 '
                                                 '(voting batches its own windows)'})
    atomic_json(meta, os.path.join(rdir, f'meta_{socket.gethostname()}_{os.getpid()}.json'))
    R = Runner(H, a)
    warmed = False
    for st in stories:
        sid = st['story_id']
        done_p = os.path.join(sdir, f'{sid}.done')
        fp = story_fp(st)
        if os.path.exists(done_p):
            dn = open(done_p).read().split()
            if dn[:1] == [fp] and (len(dn) < 2 or dn[1] == a.q_subset):
                continue
            if dn[:1] != [fp]:
                os.remove(done_p)
        if a.stop_on and os.path.exists(a.stop_on):
            log(f'{a.stop_on} exists: stopping before story {sid}')
            break
        qs = q_subset(st['questions'], a.q_subset)
        wav = load_wav(a.data_root, st)
        P_max = max(len(pf) + len(tr) for pf, tr in (H.prompt_ids(q) for q in st['questions']))
        # feasibility is a property of the story (N is fixed by the duration), not of a run: an
        # untimed encode fixes it once, so INFEASIBLE arms are recorded without being timed
        with torch.no_grad():
            N_story = int(H.encode(wav)[0].shape[0])
        B_story = H.budget(N_story, P_max, points)
        cleanup()
        path = os.path.join(sdir, f'{sid}.jsonl')
        done_q = set()
        if os.path.exists(path):
            recs = []
            for line in open(path):
                try:
                    recs.append(json.loads(line))
                except Exception:
                    pass
            if {r.get('fp') for r in recs if r.get('type') == 'story'} - {fp}:
                os.replace(path, path + f'.stale_{int(time.time())}')
                recs = []
            done_q = {(r['qid'], r['arm']) for r in recs if r.get('type') == 'tq'}
        def infeasible(arm, p):
            if arm in ('full', 'fastv') and not B_story['full_ok']:
                return {'status': 'INFEASIBLE_N', 'N': N_story}
            if arm == 'trunc' and B_story['M_trunc'] >= N_story:
                return {'status': 'same_as_full', 'N': N_story}
            if p is not None and not B_story['points'][p]['feasible']:
                return {'status': 'INFEASIBLE_K', 'N': N_story, 'K': B_story['points'][p]['K']}
            return None

        if not warmed:
            log('warm-up (discarded): every feasible arm once on the first timing question')
            for arm in arms:
                for p in (points if arm not in ('noaudio', 'full', 'trunc', 'vote') else [None]):
                    if infeasible(arm, p):
                        continue
                    try:
                        time_one(H, R, a, st, qs[0], wav, arm, p, points, P_max)
                    except SystemExit:
                        raise
                    except Exception as ex:
                        log(f'  warm-up {arm}@{p}: {type(ex).__name__} {str(ex)[:120]}')
                    cleanup()
            warmed = True
        with open(path, 'a') as fo:
            fo.write(json.dumps({'type': 'story', 'story_id': sid, 'fp': story_fp(st), 'N': N_story,
                                 'budget': B_story, 't': now()}) + '\n')
            for q in qs:
                order = list(arms)
                rng = np.random.default_rng(qseed(sid, q['qid'], 'order', 0))
                rng.shuffle(order)
                for arm in order:
                    for p in (points if arm not in ('noaudio', 'full', 'trunc', 'vote') else [None]):
                        key = arm if p is None else f'{arm}@{p}'
                        if (q['qid'], key) in done_q:
                            continue
                        r = infeasible(arm, p) or time_one(H, R, a, st, q, wav, arm, p, points, P_max)
                        r.update(type='tq', story_id=sid, qid=q['qid'], arm=key, hard=bool(q.get('hard')),
                                 answer_idx=int(q['answer_idx']), duration_s=st['duration_s'],
                                 bin=dur_bin(st['duration_s']), gpu=gname, t=now())
                        fo.write(json.dumps(r) + '\n')
                        fo.flush()
                        cleanup()
                log(f"  timed {sid}/{q['qid']}")
                write_progress(rdir, a, stories, sdir)
        open(done_p, 'w').write(f'{fp} {a.q_subset} {now()}\n')
    log('time mode finished')


def time_one(H, R, a, st, q, wav, arm, p, points, P_max):
    """One cold pipeline run: waveform in memory -> answer letter. Returns stage times."""
    ans = int(q['answer_idx'])
    sid, qid = st['story_id'], q['qid']
    sync()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    T = {}
    t0 = time.perf_counter()
    try:
        if arm == 'noaudio':
            ids = H.noaudio_ids(q)
            x = H.embed(ids)
            sync(); t1 = time.perf_counter()
            T.update(prompt_s=t1 - t0, encoder_s=0.0, fe_s=0.0, tower_s=0.0, select_s=0.0)
            sc4 = H.letter_scores(H.fwd([x]))[0]
            sync(); t4 = time.perf_counter()
            T['prefill_s'] = t4 - t1
            out = rec_ok(sc4, ans, tok=int(len(ids)))
        else:
            pf_ids, tr_ids = H.prompt_ids(q)
            pf, tr = H.embed(pf_ids), H.embed(tr_ids)
            s, tl = pf.shape[0], tr.shape[0]
            P = s + tl
            sync(); t1 = time.perf_counter()
            T['prompt_s'] = t1 - t0
            # the position budget depends on N, which is known only after encoding; trunc encodes
            # only the windows it keeps (N is a deterministic function of the duration)
            if arm == 'trunc':
                M_cap = H.MAXPOS - P_max
                need_w = int(math.ceil(M_cap / H.tpw))
                eN, enc = H.encode(wav, max_windows=need_w, timed=True)
            else:
                eN, enc = H.encode(wav, timed=True)
            sync(); t2 = time.perf_counter()
            T.update(encoder_s=t2 - t1, fe_s=enc['fe_s'], tower_s=enc['tower_s'], n_windows=enc['n_windows'])
            N = int(eN.shape[0])
            B = H.budget(N, P_max, points)
            extra = {}
            if arm in ('full', 'trunc', 'vote'):
                if arm == 'full' and not B['full_ok']:
                    return {'status': 'INFEASIBLE_N', 'N': N}
                sync(); t3 = time.perf_counter()
                T['select_s'] = t3 - t2
                if arm == 'full':
                    sc4 = H.letter_scores(H.fwd([torch.cat([pf, eN, tr], 0)]))[0]
                    tok = N + P
                elif arm == 'trunc':
                    M = int(min(N, H.MAXPOS - P_max))
                    sc4 = H.letter_scores(H.fwd([torch.cat([pf, eN[:M], tr], 0)]))[0]
                    tok = M + P
                    extra['M'] = M
                else:
                    W = H.tps * a.vote_win_s
                    wins = [(w0, min(w0 + W, N)) for w0 in range(0, N, W)]
                    wins = [w for w in wins if w[1] - w[0] >= VOTE_MIN_TOK]
                    groups = {}
                    for wi, (w0, w1) in enumerate(wins):
                        groups.setdefault(w1 - w0, []).append(wi)
                    scs = [None] * len(wins)
                    for ln, idxs in groups.items():
                        seqs = [torch.cat([pf, eN[wins[wi][0]:wins[wi][1]], tr], 0) for wi in idxs]
                        outv = batched_fwd(H, R, seqs, a.vote_batch_tokens, 'vote', pf, tr)
                        for wi, v in zip(idxs, outv):
                            scs[wi] = v
                    margins = [np.sort(v)[::-1][0] - np.sort(v)[::-1][1] for v in scs]
                    sc4 = scs[int(np.argmax(margins))]
                    tok = int(sum(w1 - w0 for w0, w1 in wins) + P * len(wins))
                    extra['nfwd'] = len(wins)
                sync(); t4 = time.perf_counter()
                T['prefill_s'] = t4 - t3
            else:
                bp = B['points'][p]
                if not bp['feasible']:
                    return {'status': 'INFEASIBLE_K', 'N': N, 'K': bp['K']}
                K, mK = bp['K'], bp['mK_eff']
                if arm == 'fastv':
                    if not B['full_ok']:
                        return {'status': 'INFEASIBLE_N', 'N': N}
                    sync(); t3 = time.perf_counter()
                    T['select_s'] = t3 - t2
                    capx, cum, _, S = H.prefix(pf, eN, tr)
                    sync(); tp = time.perf_counter()
                    sel = np.argsort(cum.sum(0))[-K:]
                    keep = H.keep_idx(s, sel, N, S)
                    tf = time.perf_counter()
                    sc4 = H.letter_scores(H.replay(capx, keep, S))[0]
                    sync(); t4 = time.perf_counter()
                    T.update(prefill_s=t4 - t3, prefix_s=tp - t3, fuse_s=tf - tp, replay_s=t4 - tf)
                    tok = K + P
                    extra['tok_prefix'] = N + P
                elif arm in S2_ARMS:
                    sc = H.prior(eN)
                    idx1 = np.sort(np.argsort(sc)[-mK:])
                    idx1_t = torch.from_numpy(idx1).to(H.dev)
                    sync(); t3 = time.perf_counter()
                    T['select_s'] = t3 - t2
                    capx, cum, _, S = H.prefix(pf, eN[idx1_t], tr)
                    sync(); tp = time.perf_counter()
                    obs = MSA.pr(cum.sum(0))
                    prk = MSA.pr(sc[idx1])
                    if arm == 's2prec':
                        conf = MSA.pr(cum.mean(0) / (cum.std(0) + 1e-8))
                        v = conf * obs + (1 - conf) * prk
                    else:
                        v = obs if arm == 's2obs' else prk
                    ssel = np.argsort(v)[-K:]
                    keep = H.keep_idx(s, ssel, mK, S)
                    tf = time.perf_counter()
                    sc4 = H.letter_scores(H.replay(capx, keep, S))[0]
                    sync(); t4 = time.perf_counter()
                    T.update(prefill_s=t4 - t3, prefix_s=tp - t3, fuse_s=tf - tp, replay_s=t4 - tf)
                    tok = K + P
                    extra['tok_prefix'] = mK + P
                else:
                    if arm == 'pool':
                        au = H.pool(eN, K)
                    else:
                        if arm == 'vad':
                            idx = np.sort(np.argsort(H.energy(wav[:enc['enc_samples']], N))[-K:])
                        elif arm == 'random':
                            idx = np.sort(np.random.default_rng(qseed(sid, qid, p, 0)).permutation(N)[:K])
                        elif arm == 'dart':
                            idx = H.dart(eN, K)
                        elif arm == 's1':
                            idx = np.sort(np.argsort(H.prior(eN))[-K:])
                        elif arm == 's1cov':
                            idx = stratified_all(H.prior(eN), K)
                        else:
                            raise ValueError(arm)
                        au = eN[torch.from_numpy(idx).to(H.dev)]
                    sync(); t3 = time.perf_counter()
                    T['select_s'] = t3 - t2
                    sc4 = H.letter_scores(H.fwd([torch.cat([pf, au, tr], 0)]))[0]
                    sync(); t4 = time.perf_counter()
                    T['prefill_s'] = t4 - t3
                    tok = K + P
                extra.update(K=K, mK=mK)
            out = rec_ok(sc4, ans, tok=int(tok), N=N, **extra)
        sync()
        T['total_s'] = time.perf_counter() - t0
        out.update({k: round(v, 5) if isinstance(v, float) else v for k, v in T.items()})
        out['peak_mem_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        out['peak_minus_idle_gb'] = round((torch.cuda.max_memory_allocated() - H.idle_mem) / 2 ** 30, 3)
        R.ok()
        return out
    except torch.cuda.OutOfMemoryError:
        R.n_oom += 1
        R.n_oom_run += 1
        cleanup()
        if R.n_oom_run >= OOM_RUN_ABORT:
            raise SystemExit('aborting: consecutive OOMs')
        return {'status': 'OOM'}


# ----------------------------------------------------------------------------- provenance
def run_meta(H, a, info, extra=None):
    import transformers
    mods = {}
    for mname in ('model_loader', 'probe_learnability', 'ibm_baselines', 'evict_sonic',
                  'early_cut_validate', 'msweep_ablation', 'msweep_mcq'):
        m = sys.modules.get(mname)
        if m is not None:
            mods[os.path.basename(m.__file__)] = {'path': m.__file__, 'md5': md5_file(m.__file__)}
    for k, v in DEPLOYED_MD5.items():
        if mods.get(k, {}).get('md5') != v:
            raise SystemExit(f'deployed {k} md5 {mods.get(k)} != {v}')
    man = os.path.join(a.data_root, 'manifest.json')
    d = {'script': os.path.abspath(__file__), 'script_md5': md5_file(os.path.abspath(__file__)),
         'argv': sys.argv, 'args': vars(a), 'mode': a.mode, 'arch': a.arch, 'model_id': H.model_id,
         'host': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0),
         'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
         'torch': torch.__version__, 'transformers': transformers.__version__, 'python': platform.python_version(),
         'deployed_modules': mods, 'prior_path': H.prior_path, 'prior_sha1': H.prior_sha1,
         'manifest_path': man, 'manifest_sha256': sha256_file(man) if os.path.exists(man) else None,
         'manifest_status': info.get('status'), 'manifest_stats': info.get('stats'),
         'MAXPOS': H.MAXPOS, 'chunk_s': CHUNK_S, 'tok_per_s': H.tps, 'L': a.L, 'g_last': a.g_last,
         'obs_rows': 'text', 'fusion': 'prec', 'points': POINTS[a.arch], 'batch_tokens': a.batch_tokens,
         'diffs': DIFFS, 'started': now()}
    if extra:
        d.update(extra)
    return d


# ----------------------------------------------------------------------------- selftest
def run_selftest(H, a):
    """Equivalence checks against the deployed code on a short clip of a real recording."""
    stories, info = load_manifest(a.data_root)
    st = stories[0]
    q = st['questions'][0]
    wav = load_wav(a.data_root, st)
    res = {'story_id': st['story_id'], 'qid': q['qid'], 'checks': {}}
    C = res['checks']
    fails = []

    def check(name, ok, **kw):
        C[name] = dict(pass_=bool(ok), **kw)
        log(f"[selftest] {name}: {'PASS' if ok else 'FAIL'} {json.dumps(kw, default=float)[:400]}")
        if not ok:
            fails.append(name)

    clip_s = a.selftest_clip_s
    clip = wav[:int(clip_s * 16000)]
    item = {'q': q['question'], 'opts': q['options'], 'wav': clip, 'gold': LETTERS[int(q['answer_idx'])]}
    # (1) prompt ids and (2) encoder output vs deployed build_seq
    with torch.no_grad():
        pf_d, enc_d, tr_d, s_d, cids_d = build_seq(H.proc, H.thinker, H.audio_tok, item, H.dev, H.arch)
    pf_ids, tr_ids = H.prompt_ids(q)
    eN, _ = H.encode(clip)
    pf, tr = H.embed(pf_ids), H.embed(tr_ids)
    check('prompt_embeddings_equal', pf.shape == pf_d.shape and tr.shape == tr_d.shape
          and torch.equal(pf, pf_d) and torch.equal(tr, tr_d), s=int(pf.shape[0]), t=int(tr.shape[0]),
          s_deployed=int(s_d))
    check('cids_equal', cids_d == H.cids, cids=H.cids)
    same_shape = eN.shape == enc_d.shape
    check('encoder_equal_deployed', same_shape and torch.equal(eN, enc_d), shape=list(eN.shape),
          deployed_shape=list(enc_d.shape),
          max_abs=float((eN.float() - enc_d.float()).abs().max()) if same_shape else None)
    N = int(eN.shape[0])
    log(f'[selftest] clip {clip_s}s -> N={N} ({N / clip_s:.2f} tok/s), s={pf.shape[0]}, t={tr.shape[0]}')
    check('token_rate', abs(N / clip_s - H.tps) < 0.2, tok_per_s=N / clip_s, expected=H.tps)
    # (3) windowing
    if H.arch == 'qwen2_5':
        long = wav[:int(240 * 16000)]
        e1, _ = H.encode(long)                            # one window (<300 s)
        saved = globals()['CHUNK_S']
        globals()['CHUNK_S'] = 120
        e2, _ = H.encode(long)                            # two 120-s windows
        globals()['CHUNK_S'] = saved
        ok = e1.shape == e2.shape
        cosv = torch.nn.functional.cosine_similarity(e1.float(), e2.float(), dim=1) if ok else None
        s1_, s2_ = H.prior(e1), H.prior(e2)
        ov = {}
        for p, (r1, r2) in POINTS[H.arch].items():
            K = max(1, int(len(s1_) * r2))
            ov[p] = len(set(np.argsort(s1_)[-K:]) & set(np.argsort(s2_)[-K:])) / K
        # the tower is chunk-local (bit-exact, checked separately); what moves is the Whisper
        # feature extractor's per-call dynamic-range floor (log-mel clamped at the call max - 8),
        # which only touches near-silent frames -- so this is a report with a loose sanity bound
        check('encoder_window_report_3b', ok and float(cosv.mean()) > 0.99,
              mean_cos=float(cosv.mean()) if ok else None, min_cos=float(cosv.min()) if ok else None,
              frac_cos_gt_0999=float((cosv > 0.999).float().mean()) if ok else None, s1_topK_overlap=ov,
              note='report: 240 s as one call vs two 120-s windows (per-call feature-extractor floor)')
    else:
        long = wav[:int(600 * 16000)]
        x, m = H.features(long)
        e1 = H.tower(x, m)                                # single 600-s call (global attention)
        e2, _ = H.encode(long)                            # two 300-s windows
        ok = e1.shape == e2.shape
        cos = torch.nn.functional.cosine_similarity(e1.float(), e2.float(), dim=1) if ok else None
        s1_, s2_ = H.prior(e1), H.prior(e2)
        rho = float(np.corrcoef(MSA.pr(s1_), MSA.pr(s2_))[0, 1]) if ok else None
        ov = {}
        for p, (r1, r2) in POINTS[H.arch].items():
            K = max(1, int(len(s1_) * r2))
            ov[p] = len(set(np.argsort(s1_)[-K:]) & set(np.argsort(s2_)[-K:])) / K
        check('encoder_window_report_30b', ok, n=int(e1.shape[0]), mean_cos=float(cos.mean()) if ok else None,
              min_cos=float(cos.min()) if ok else None, prior_rank_corr=rho, s1_topK_overlap=ov,
              note='report only: 600 s single call vs two 300-s windows (the 30B tower attends globally in a call)')
        del e1, e2
    cleanup()
    # (4) LastOnly vs full logits, and sdpa vs eager
    seq = torch.cat([pf, eN, tr], 0)
    with torch.no_grad():
        lg_last = H.fwd([seq])[0]
        H.thinker.lm_head = H.lm_head
        am = torch.ones((1, seq.shape[0]), dtype=torch.long, device=H.dev)
        lg_full = H.thinker(inputs_embeds=seq.unsqueeze(0), attention_mask=am, use_cache=False,
                            return_dict=True).logits[0, -1]
        H.thinker.lm_head = LastOnly(H.lm_head)
    d_lo = float((lg_last.float() - lg_full.float()).abs().max())
    sc_lo = H.letter_scores(lg_full)[0]
    check('lastonly_equal', d_lo <= 0.25 and int(np.argmax(sc_lo)) == int(np.argmax(H.letter_scores(lg_last)[0])),
          max_abs=d_lo, bit_equal=bool(torch.equal(lg_last, lg_full)))
    sc_sdpa = H.letter_scores(lg_last)[0]
    set_attn(H.thinker, 'eager')
    with torch.no_grad():
        lg_e = H.thinker(inputs_embeds=seq.unsqueeze(0), attention_mask=am, use_cache=False,
                         return_dict=True).logits[0, -1]
    sc_eager = H.letter_scores(lg_e)[0]
    d_se = float(np.abs(sc_sdpa - sc_eager).max())
    # sdpa and eager differ by kernel rounding, which a 36/48-layer stack (and MoE routing on the
    # 30B) amplifies to a few bf16 ulps of the letter logits; every arm here runs sdpa, so the
    # comparisons are unaffected -- the bound is a sanity check, the magnitude is reported (D3)
    check('sdpa_vs_eager_scores', int(np.argmax(sc_sdpa)) == int(np.argmax(sc_eager)) and d_se <= 1.0,
          max_abs_letter=d_se, sdpa=list(sc_sdpa), eager=list(sc_eager))
    # deployed choice_p on the eager logits equals ours
    p_dep = MSA.choice_p(lg_e, cids_d)
    p_our = np.exp(sc_eager - sc_eager.max()); p_our /= p_our.sum()
    check('choice_p_equal', np.allclose(p_dep, p_our, atol=1e-12), deployed=list(p_dep), ours=list(p_our))
    # (5) tapped rows vs output_attentions (eager) on the full clip sequence
    with torch.no_grad():
        out_e = H.thinker(inputs_embeds=seq.unsqueeze(0), attention_mask=am, use_cache=False,
                          output_attentions=True, return_dict=True)
        s = pf.shape[0]
        ref = np.zeros((out_e.attentions[0].shape[1], N))
        ref8 = np.zeros(N)
        for l in range(H.L):
            ref += out_e.attentions[l][0, :, s + N:, s:s + N].sum(dim=1).float().cpu().numpy()
            ref8 += out_e.attentions[l][0, :, -8:, s:s + N].float().sum(dim=(0, 1)).cpu().numpy()
        del out_e
    set_attn(H.thinker, 'sdpa')
    cleanup()
    capx, cum, cum8, S = H.prefix(pf, eN, tr, want8=True)
    rk = float(np.corrcoef(MSA.pr(cum.sum(0)), MSA.pr(ref.sum(0)))[0, 1])
    rkc = float(np.corrcoef(MSA.pr(cum.mean(0) / (cum.std(0) + 1e-8)), MSA.pr(ref.mean(0) / (ref.std(0) + 1e-8)))[0, 1])
    ov = {}
    for p, (r1, r2) in POINTS[H.arch].items():
        K = max(1, int(N * r2))
        ov[p] = len(set(np.argsort(cum.sum(0))[-K:]) & set(np.argsort(ref.sum(0))[-K:])) / K
    ov8 = len(set(np.argsort(cum8)[-max(1, N // 4):]) & set(np.argsort(ref8)[-max(1, N // 4):])) / max(1, N // 4)
    # the reference is an EAGER forward, so layer-1 rows also carry the sdpa-vs-eager drift of
    # layer 0's output; what the cut uses (ranks, kept set) must still agree
    check('tap_rows_vs_output_attentions', rk >= 0.9995 and min(ov.values()) >= 0.99,
          obs_rank_corr=rk, conf_rank_corr=rkc, topK_overlap=ov, max_abs_rowsum=float(np.abs(cum - ref).max()),
          fastv8_top25_overlap=ov8)
    # (6) replay with everything kept == direct forward (sdpa)
    with torch.no_grad():
        lg_rep = H.replay(capx, list(range(S)), S)
    sc_rep = H.letter_scores(lg_rep)[0]
    d_rep = float(np.abs(sc_rep - sc_sdpa).max())
    check('replay_all_vs_forward', d_rep < 0.25 and int(np.argmax(sc_rep)) == int(np.argmax(sc_sdpa)),
          max_abs_letter=d_rep)
    del capx
    cleanup()
    # (7) deployed PREC (eager capture on the shortlist, msweep_ablation.capture logic) vs ours
    sc_prior = H.prior(eN)
    sc_cpu = ridge_pred(H.w, eN.float().cpu().numpy())
    for p, (r1, r2) in POINTS[H.arch].items():
        K = max(1, int(N * r2))
        mK = min(N, max(K, int(N * r1)))
        ovp = len(set(np.argsort(sc_prior)[-K:]) & set(np.argsort(sc_cpu)[-K:])) / K
        check(f'prior_gpu_vs_deployed@{p}', ovp >= 0.999, max_abs=float(np.abs(sc_prior - sc_cpu).max()),
              topK_overlap=ovp)
        idx1 = np.array(sorted(np.argsort(sc_cpu)[-mK:].tolist()))
        # deployed capture: eager, output_attentions, LayerCapture over all layers
        set_attn(H.thinker, 'eager')
        H.thinker.lm_head = H.lm_head
        with torch.no_grad():
            sq = torch.cat([pf, eN[idx1], tr], 0).unsqueeze(0)
            am2 = torch.ones(sq.shape[:2], dtype=torch.long, device=H.dev)
            with ECV.LayerCapture(H.layers) as capt:
                o2 = H.thinker(inputs_embeds=sq, attention_mask=am2, use_cache=False, output_attentions=True,
                               return_dict=True)
            capd = capt.cap
            Hh = o2.attentions[0].shape[1]
            cumd = np.zeros((Hh, mK))
            for l in range(H.L):
                cumd += o2.attentions[l][0, :, slice(s + mK, None), s:s + mK].sum(dim=1).float().cpu().numpy()
            del o2
            obs_d = MSA.pr(cumd.sum(0)); conf_d = MSA.pr(cumd.mean(0) / (cumd.std(0) + 1e-8))
            prk_d = MSA.pr(sc_cpu[idx1])
            score_d = conf_d * obs_d + (1 - conf_d) * prk_d
            Sd = s + mK + tr.shape[0]
            ssel_d = np.argsort(score_d)[-K:]
            keep_d = sorted(list(range(s)) + [s + j for j in ssel_d.tolist()] + list(range(s + mK, Sd)))
            lg_d = ECV.replay_from_L(H.layers, H.norm, H.lm_head, capd[H.L][0], capd[H.L][1], H.L, keep_d, Sd, 1)[-1]
            del capd
        H.thinker.lm_head = LastOnly(H.lm_head)
        set_attn(H.thinker, 'sdpa')
        cleanup()
        sc_d = H.letter_scores(lg_d)[0]
        # ours
        idx1o = np.sort(np.argsort(sc_prior)[-mK:])
        capo, cumo, _, So = H.prefix(pf, eN[torch.from_numpy(idx1o).to(H.dev)], tr)
        obs = MSA.pr(cumo.sum(0)); conf = MSA.pr(cumo.mean(0) / (cumo.std(0) + 1e-8)); prk = MSA.pr(sc_prior[idx1o])
        score = conf * obs + (1 - conf) * prk
        ssel = np.argsort(score)[-K:]
        with torch.no_grad():
            lg_o = H.replay(capo, H.keep_idx(s, ssel, mK, So), So)
        sc_o = H.letter_scores(lg_o)[0]
        del capo
        cleanup()
        setd = set(idx1[ssel_d].tolist()); seto = set(idx1o[ssel].tolist())
        ovs = len(setd & seto) / K
        dl = float(np.abs(sc_o - sc_d).max())
        check(f'prec_vs_deployed@{p}', ovs >= 0.99 and int(np.argmax(sc_o)) == int(np.argmax(sc_d)),
              K=K, mK=mK, selection_overlap=ovs, max_abs_letter=dl, ours=list(sc_o), deployed=list(sc_d))
        # selectors vs deployed numpy
        ref_pool = uniform_pool(eN, K).to(eN.dtype)
        our_pool = H.pool(eN, K)
        dp = (ref_pool.float() - our_pool.float()).abs()
        ulp = float((dp / (ref_pool.float().abs().clamp(min=1e-6) * 2 ** -7)).max())
        feq = float((dp == 0).float().mean())
        check(f'pool_vs_deployed@{p}', ref_pool.shape == our_pool.shape and feq >= 0.99 and ulp <= 2.01,
              max_abs=float(dp.max()), max_ulp=ulp, frac_equal=feq)
        e_ref = MSA.energy_score(clip[:len(clip)], N)
        e_our = H.energy(clip, N)
        vr = set(np.argsort(e_ref)[-K:]); vo = set(np.argsort(e_our)[-K:])
        check(f'vad_vs_deployed@{p}', len(vr & vo) / K >= 0.999, max_abs=float(np.abs(e_ref - e_our).max()),
              overlap=len(vr & vo) / K)
        d_ref = set(MSA._dart(eN.float().cpu().numpy(), K).tolist()); d_our = set(H.dart(eN, K).tolist())
        check(f'dart_vs_deployed@{p}', len(d_ref & d_our) / K >= 0.99, overlap=len(d_ref & d_our) / K)
        c_ref = _stratified_ref(np.arange(N), sc_cpu, K); c_our = stratified_all(sc_cpu, K)
        check(f's1cov_vs_deployed@{p}', np.array_equal(c_ref, c_our), n=int(len(c_our)))
        # batched vs unbatched forward on the pre-thinker sequences
        seqs = [torch.cat([pf, our_pool, tr], 0), torch.cat([pf, eN[np.sort(np.argsort(sc_prior)[-K:])], tr], 0),
                torch.cat([pf, eN[torch.from_numpy(H.dart(eN, K)).to(H.dev)], tr], 0)]
        with torch.no_grad():
            b = H.letter_scores(H.fwd(seqs))
            u = np.stack([H.letter_scores(H.fwd([x]))[0] for x in seqs])
        check(f'batched_vs_unbatched@{p}', np.array_equal(b.argmax(1), u.argmax(1)) and np.abs(b - u).max() < 0.5,
              max_abs_letter=float(np.abs(b - u).max()))
    res['fails'] = fails
    res['n_checks'] = len(C)
    res['finished'] = now()
    odir = os.path.join(a.out_root, a.arch, 'selftest')
    os.makedirs(odir, exist_ok=True)
    meta = run_meta(H, a, info)
    res['meta'] = meta
    atomic_json(res, os.path.join(odir, f'selftest_{a.tag}.json'))
    log(f'[selftest] {len(C) - len(fails)}/{len(C)} checks passed; fails: {fails}')
    if fails:
        sys.exit(2)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['selftest', 'acc', 'time'])
    p.add_argument('--arch', required=True, choices=['qwen2_5', 'qwen3'])
    p.add_argument('--model_id', default='')
    p.add_argument('--data_root', default=os.path.join(os.environ.get('AA_DATA_ROOT', 'data'), 'longnat'))
    p.add_argument('--out_root', default=os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'longnat'))
    p.add_argument('--prior_npy', default='')
    p.add_argument('--tag', default='main')
    p.add_argument('--arms', default='', help='comma list; default all')
    p.add_argument('--points', default='', help='comma list of cons,aggr; default both')
    p.add_argument('--stories', default='', help='comma list of story ids')
    p.add_argument('--max_stories', type=int, default=0)
    p.add_argument('--max_q', type=int, default=0, help='plumbing only: questions per story')
    p.add_argument('--q_subset', default='all', choices=['all', 'even', 'time2', 'time1'])
    p.add_argument('--L', type=int, default=2)
    p.add_argument('--g_last', type=int, default=8)
    p.add_argument('--batch_tokens', type=int, default=65536)
    p.add_argument('--vote_batch_tokens', type=int, default=65536)
    p.add_argument('--vote_win_s', type=int, default=60)
    p.add_argument('--random_draws', type=int, default=2)
    p.add_argument('--head_chunk', type=int, default=8)
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--selftest_clip_s', type=float, default=75.0)
    p.add_argument('--stop_on', default='', help='stop before the next story once this file exists')
    a = p.parse_args()
    log(f'longnat_qa {a.mode} {a.arch} tag={a.tag} host={socket.gethostname()} '
        f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES", "")} pid={os.getpid()}')
    H = Harness(a)
    if a.mode == 'selftest':
        run_selftest(H, a)
    elif a.mode == 'acc':
        run_acc(H, a)
    else:
        run_time(H, a)


if __name__ == '__main__':
    main()
