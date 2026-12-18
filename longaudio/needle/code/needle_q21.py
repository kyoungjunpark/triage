"""Q21 RERUN-A, item (c) Q13/F16: the needle re-run with the DEPLOYED Triage.

Replaces tab:longaudio, tab:multineedle and C1's needle paragraph (appendix/C1-design-sweeps.tex:57-63), whose runs used
Stage 1 only with a prior fit inside the run (tab:longaudio, tab:multineedle) or last-8-row Stage 2 picked by an accuracy
rule (C1). Deployed here (body/04-triage.tex:25, appendix/C2-calibration.tex:3):
  Stage 1  the frozen universal prior (sha1-checked), top-mK of ridge_pred
  Stage 2  attention from EVERY prompt row after the audio to the shortlist, layers 0..L-1 (L=2), fused with the prior by
           the PREC rule of msweep_ablation stage12 (conf*obs + (1-conf)*prior rank), top-K, layers L.. replayed on the kept
           positions (ECV.replay_from_L)
  budgets  (r1, r2) picked without labels by needle_pick.py from this script's cal mode

A patched COPY of code/longaudio_qa.py (md5 563a9d2d, frozen, never edited); needle_q21.diff is the diff. Everything that
differs from the harness, and why, is in PROTOCOL.txt section 5. What is verbatim: load_race, read_wav, encode, g_of, the
in-run prior recipe, _set_attn, LET/CAND, prompt_txt, prompt_len, splice, ask/ask_conf's answer rule, _rope, run_prefix,
the stream construction, the oracle span, window voting, the shortlist width and its position-budget clamp, and both item
selections (old = backup/code_0818/longaudio_qa.py md5 233a88da; SEL = code/longaudio_qa.py md5 563a9d2d).

Modes (one per process; run.sh chains them):
  selftest  eager. (1) the in-run prior, the harness's own Stage-1 recipe that the printed 'Triage' rows used, fit ONCE on
            items[:40] and saved with its sha1 (later modes check it). (2) Self-test A, FATAL: the hand-rolled all-row
            Stage-2 rows against msweep_ablation.capture's output_attentions, both eager on one input: rank corr of the
            fused score >= .9999 and top-K overlap >= .99 at K = .10/.25/.45 N. (3) Self-test B, report only: the sdpa
            prefix this run uses against the eager capture (score ranks, top-K overlap, replayed letter logits).
  cal       SEL items, offsets 0 and 100 (30 each), needle at .5, 600 and 1200 s: full audio, 7 Stage-1-only cells
            (universal prior, r2 grid) and 28 two-stage cells (r2 < r1), with the 4 letter logits of each.
  long      tab:longaudio's items (old selection, 1200-2700 s x needle at .15/.5/.85 x 100) and a SEL extension (offset
            100, 30 items, 1800 and 2700 s): single call, full, oracle, voting, the printed Triage row (in-run prior,
            keep .25), Stage 1 only (universal) at .25 and at the picked r2s, deployed two-stage at the two picks.
  multi     tab:multineedle's items (old selection, 1200 s, k = 1,2,3,4,8 needles x 100): full, the printed Triage row,
            pooling .25, truncation .25, oracle (first needle), Stage 1 only (universal), deployed at the picks.
Failures are loud: CUDA OOM or any exception exits non-zero; a context overflow is a recorded outcome ('context'), as in
the harness. Per-item JSON written atomically with the mode's config fingerprint; a rerun resumes and a changed config is
fatal. --smoke_cfg (CPU smoke only) is accepted only with --smoke.
"""
from __future__ import annotations
import os, sys, json, argparse, time, hashlib, math
import numpy as np
import torch
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker
from probe_learnability import ridge_fit, ridge_pred
import early_cut_validate as ECV
from msweep_ablation import pr                     # deployed rank helper, imported unchanged

CHUNK_S = 300.0          # replaced by the extractor's own window (harness logic)

C = dict(
    n_train=40, n_fit=40,
    R1=[0.35, 0.5, 0.65, 0.85, 1.0], R2=[0.1, 0.2, 0.25, 0.35, 0.45, 0.55, 0.65],
    cal_durs=[600.0, 1200.0], cal_offs=[0, 100], cal_n=30, cal_pos=0.5,
    long_durs=[1200.0, 1500.0, 1800.0, 2100.0, 2400.0, 2700.0], long_pos=[0.15, 0.5, 0.85], long_n=100,
    selx_durs=[1800.0, 2700.0], selx_off=100, selx_n=30, selx_pos=0.5,
    multi_ks=[1, 2, 3, 4, 8], multi_n=100, multi_dur=1200.0, multi_pos=0.5,
    need_max_sel=19,          # ceil(2700/150)+1: every needle_v2 file ran --durations 600,1200,1800,2700 in one process
    old_want=340,             # backup harness: load_race(n_train + n_items + 200), n_items 100
    sel_want=440,             # SEL harness: load_race(n_train + 400)
    tps_nominal=25.0, w_nominal=1500,   # Aug-11 harness (tab:longaudio files): 1500 tok/min assumed, fixed 1500-token window
    keep_printed=0.25,
    st_sec=60.0, st_tok=1500, st_short=0.5, st_fracs=[0.10, 0.25, 0.45],
    maxpos=None, L=2,
)
EXPECT = {'selftest': 1, 'cal': None, 'long': None, 'multi': None}   # filled from C in expected_count()


def expected_count(mode):
    if mode == 'selftest':
        return 1
    if mode == 'cal':
        return len(C['cal_durs']) * len(C['cal_offs']) * C['cal_n']
    if mode == 'long':
        return len(C['long_durs']) * len(C['long_pos']) * C['long_n'] + len(C['selx_durs']) * C['selx_n']
    if mode == 'multi':
        return len(C['multi_ks']) * C['multi_n']
    raise ValueError(mode)


def pairs():
    return [(r1, r2) for r1 in C['R1'] for r2 in C['R2'] if r2 < r1]


def ck(r1, r2):
    return f"{r1},{r2}"


def sha1_file(fn):
    h = hashlib.sha1()
    with open(fn, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def md5_file(fn):
    return hashlib.md5(open(fn, 'rb').read()).hexdigest()


def atomic_json(obj, fn):
    tmp = fn + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, fn)


def softmax4(v):
    v = np.asarray(v, float)
    e = np.exp(v - v.max())
    return (e / e.sum()).tolist()


# ------------------------------------------------------------------ harness functions, verbatim (module level here)
def load_race(data_root, want):
    AM = os.path.join(data_root, 'audiomarathon', 'race_audio')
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
    return AM, items


def read_wav(AM, ap):
    w, sr = sf.read(os.path.join(AM, ap))
    w = np.asarray(w, np.float32)
    if w.ndim > 1:
        w = w.mean(1)
    if sr != 16000:
        idx = (np.arange(int(len(w) * 16000 / sr)) * sr / 16000).astype(int)
        w = w[np.clip(idx, 0, len(w) - 1)]
    return w


# ------------------------------------------------------------------ item selection (both harness versions, verbatim)
def select_old(pool, qi, dur, K_ND):
    """backup/code_0818/longaudio_qa.py (233a88da): the tab:longaudio / tab:multineedle files. No filler de-duplication."""
    need = int(np.ceil(dur / 150.0)) + 1
    bases = [pool[(qi * 7 + 13 * m) % max(1, len(pool) - need)] for m in range(K_ND)]
    fillers = [pool[(qi * 7 + 1 + j) % len(pool)] for j in range(need)]
    return bases, fillers


def select_sel(pool, SEL, qi, dur, K_ND):
    """code/longaudio_qa.py (563a9d2d): the needle_v2 (C1) files. Fillers skip the answer-bearing articles."""
    need = int(np.ceil(dur / 150.0)) + 1
    bases = [pool[int(SEL[(qi * K_ND + m) % len(SEL)])] for m in range(K_ND)]
    _bp = {b['audio_path'] for b in bases}
    fillers, j = [], 0
    while len(fillers) < need:
        f = pool[(qi * 7 + 1 + j) % len(pool)]
        j += 1
        if f['audio_path'] not in _bp:
            fillers.append(f)
    return bases, fillers


def plan_stream(lens, bases, fillers, dur, needle_pos):
    """The harness's stream construction on article LENGTHS (lens: audio_path -> samples at 16 kHz). Returns the article
    order, the first needle's index and the fillers actually used. Identical control flow to the harness loop."""
    K_ND = len(bases)
    want_at = [needle_pos] if K_ND == 1 else [(m + 1) / (K_ND + 1) for m in range(K_ND)]
    order, tgt_idx, placed_n, used = [], None, 0, []
    tot = lambda: sum(lens[x] for x in order)
    for j, f in enumerate(fillers):
        while placed_n < K_ND and tot() >= want_at[placed_n] * dur * 16000:
            if placed_n == 0:
                tgt_idx = len(order)
            order.append(bases[placed_n]['audio_path']); placed_n += 1
        order.append(f['audio_path']); used.append(f['audio_path'])
        if tot() >= dur * 16000:
            break
    while placed_n < K_ND:                    # stream ran out before every needle landed
        pos = len(order) // 2 + placed_n
        if placed_n == 0:
            tgt_idx = pos
        order.insert(pos, bases[placed_n]['audio_path']); placed_n += 1
    return order, tgt_idx, used


def main():
    global CHUNK_S
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['selftest', 'cal', 'long', 'multi'])
    p.add_argument('--model_id', required=True)
    p.add_argument('--arch', default='qwen2_5')
    p.add_argument('--data_root', default=os.environ.get('AA_DATA_ROOT', 'data'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--prior_npy', required=True)
    p.add_argument('--prior_sha1', required=True)
    p.add_argument('--outdir', required=True)
    p.add_argument('--picks', default='', help='picks.json from needle_pick.py (long, multi)')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--smoke_cfg', default='', help='JSON overrides of C; CPU smoke only')
    a = p.parse_args()
    if a.smoke_cfg and not a.smoke:
        raise SystemExit('[cfg] --smoke_cfg without --smoke: overrides are for the CPU smoke only')
    if a.smoke:
        for k, v in json.loads(a.smoke_cfg or '{}').items():
            if k not in C:
                raise SystemExit(f'[cfg] unknown override {k}')
            C[k] = v
    if a.arch != 'qwen2_5':
        raise SystemExit('[cfg] this re-run is Qwen2.5-Omni-3B only')
    dev = a.device
    L = int(C['L'])
    R = a.outdir
    MD = os.path.join(R, a.mode); ID = os.path.join(MD, 'items')
    os.makedirs(ID, exist_ok=True)

    # ---- the universal prior (msweep_ablation's name check + an explicit sha1), loaded exactly as msweep_ablation does
    if not os.path.basename(a.prior_npy).startswith(f'universal_prior_{a.arch}'):
        raise SystemExit(f'[prior] {a.prior_npy} is not a {a.arch} prior')
    if sha1_file(a.prior_npy) != a.prior_sha1:
        raise SystemExit(f'[prior] sha1 {sha1_file(a.prior_npy)} != expected {a.prior_sha1}')
    w_u = np.load(a.prior_npy)

    # ---- items: both harness versions index the same list (all 237 existing articles); checked, not assumed
    AM, items = load_race(a.data_root, C['n_train'] + 400)
    _, items_old = load_race(a.data_root, C['old_want'])
    if [it['audio_path'] for it in items] != [it['audio_path'] for it in items_old]:
        raise SystemExit(f'[split] load_race({C["old_want"]}) and load_race({C["n_train"] + 400}) differ '
                         f'({len(items_old)} vs {len(items)} articles): the two selections would index different pools')
    train, pool = items[:C['n_train']], items[C['n_train']:]
    SEL = np.random.default_rng(12345).permutation(max(1, len(pool) - C['need_max_sel']))
    print(f'RACE articles {len(items)}; train {len(train)}; pool {len(pool)}; SEL length {len(SEL)}', flush=True)

    # ---- model: eager load, as the harness (the in-run prior needs attention weights); the later modes switch to sdpa
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn='eager')
    _fe = getattr(proc, 'feature_extractor', None)
    _ns = getattr(_fe, 'n_samples', None)
    if _ns:
        CHUNK_S = float(_ns) / 16000.0
    print(f'extractor window = {CHUNK_S:.0f} s', flush=True)
    tcfg = getattr(thinker.config, 'text_config', thinker.config)
    MAXPOS = int(C['maxpos'] or getattr(tcfg, 'max_position_embeddings', 32768))
    emb = thinker.get_input_embeddings()
    dtype = next(thinker.parameters()).dtype
    print(f'max_position_embeddings={MAXPOS}', flush=True)
    _core, layers, lnorm, lm_head = ECV.get_core(thinker)
    NL = len(layers)

    @torch.no_grad()
    def encode(wav):
        out = []
        step = int(CHUNK_S * 16000)
        for s0 in range(0, len(wav), step):
            seg = wav[s0:s0 + step]
            if len(seg) < 16000:
                break
            f = proc(text='x', audio=[seg], sampling_rate=16000, return_tensors='pt')
            infe = f['input_features'].to(dev)
            e = thinker.get_audio_features(infe, feature_attention_mask=f.get('feature_attention_mask'))
            if e.dim() == 3:
                e = e.reshape(-1, e.shape[-1])
            out.append(e)
        return torch.cat(out, 0) if out else None

    @torch.no_grad()
    def g_of(e):
        seq = e.unsqueeze(0).to(dtype)
        o = thinker.model(inputs_embeds=seq, use_cache=False, output_attentions=True, return_dict=True)
        n = e.shape[0]
        g = torch.zeros(n, device=dev)
        for att in o.attentions:
            g += att[0, :, :n, :n].sum(dim=(0, 1)).float()
        del o
        if dev.startswith('cuda'):
            torch.cuda.empty_cache()
        return g.cpu().numpy()

    def _set_attn(m, impl):
        if hasattr(m, 'config'):
            try: m.config._attn_implementation = impl
            except Exception: pass
        for c in m.children(): _set_attn(c, impl)

    LET = ['A', 'B', 'C', 'D']
    CAND = [proc.tokenizer(f' {Lt}', add_special_tokens=False)['input_ids'][-1] for Lt in LET]

    def prompt_txt(it):
        q = it['question']; opts = it['options']
        return ('<|im_start|>user\n' + '<|AUDIO|>' + f"\n{q}\n"
                + '\n'.join(f'{Lt}. {o}' for Lt, o in zip(LET, opts))
                + '\nAnswer with the letter only.<|im_end|>\n<|im_start|>assistant\n')

    def prompt_len(it):
        return len(proc.tokenizer(prompt_txt(it))['input_ids']) - 1

    def splice(e_audio, it):
        ids = proc.tokenizer(prompt_txt(it), return_tensors='pt')['input_ids'][0].to(dev)
        pos = (ids == audio_tok).nonzero(as_tuple=True)[0]
        cut = int(pos[0]) if len(pos) else len(ids) // 2
        ev = emb(ids)
        seq = torch.cat([ev[:cut], e_audio.to(dtype), ev[cut + (1 if len(pos) else 0):]], 0).unsqueeze(0)
        return seq, cut

    def _empty():
        if dev.startswith('cuda'):
            torch.cuda.empty_cache()

    def set_sdpa():
        """_set_attn(thinker, 'sdpa') as the harness, then FATAL unless every config the thinker's modules carry now says sdpa
        (a silent failure would leave eager attention: wrong self-test B and a 30k-token eager forward)."""
        from transformers import PretrainedConfig
        _set_attn(thinker, 'sdpa')
        got = {getattr(m.config, '_attn_implementation', None) for m in thinker.modules()
               if isinstance(getattr(m, 'config', None), PretrainedConfig)}
        if got != {'sdpa'}:
            raise SystemExit(f'[attn] the sdpa switch did not take effect: {sorted(map(str, got))}')

    def peak_reset():
        if dev.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()

    def peak_gib():
        return round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.startswith('cuda') else None

    @torch.no_grad()
    def ask_v(e_audio, it):
        """ask(): the same forward and the same answer rule (argmax over the 4 letter logits); returns the 4 logits."""
        seq, _ = splice(e_audio, it)
        S = int(seq.shape[1])
        if S > MAXPOS:
            return None, 'context', S
        o = thinker(inputs_embeds=seq, use_cache=False, return_dict=True)
        lg = o.logits[0, -1]
        v = [float(lg[c]) for c in CAND]
        del o; _empty()
        return v, None, S

    @torch.no_grad()
    def ask_conf(e_audio, it):
        """Verbatim: the top-1 margin, so windows can be compared."""
        seq, _ = splice(e_audio, it)
        if seq.shape[1] > MAXPOS:
            return None, -1e9
        o = thinker(inputs_embeds=seq, use_cache=False, return_dict=True)
        lg = o.logits[0, -1]
        v = np.array([float(lg[c]) for c in CAND])
        del o; _empty()
        order = np.argsort(-v)
        return LET[int(order[0])], float(v[order[0]] - v[order[1]])

    _MOD = sys.modules[type(thinker).__module__]
    _MROPE = getattr(_MOD, 'apply_multimodal_rotary_pos_emb', None)
    _ROPE1 = getattr(_MOD, 'apply_rotary_pos_emb', None)
    _RKV = _MOD.repeat_kv

    class _StopForward(Exception):
        pass

    def _rope(attn, x, cos, sin):
        if _MROPE is not None:
            y, _ = _MROPE(x, x, cos, sin, attn.rope_scaling['mrope_section'])
        else:
            y, _ = _ROPE1(x, x, cos, sin)
        return y

    @torch.no_grad()
    def attn_rows_from(layer, cap, q0):
        """Softmax attention of query rows q0..S-1 (every prompt row after the audio) over the whole sequence, [H, S-q0, S].
        The harness's attn_rows with the row set changed from the last g to q0.., and the weights cast back to the
        model dtype as eager_attention_forward returns them (output_attentions is what msweep_ablation.capture reads)."""
        args, kw = cap
        hs = args[0] if args else kw['hidden_states']
        S = hs.shape[1]
        g = S - q0
        attn = layer.self_attn
        hd = attn.head_dim or (attn.hidden_size // attn.num_heads)
        h = layer.input_layernorm(hs)
        q = attn.q_proj(h[:, q0:]).view(1, g, -1, hd).transpose(1, 2)
        k = attn.k_proj(h).view(1, S, -1, hd).transpose(1, 2)
        cos, sin = kw['position_embeddings']
        q = _rope(attn, q, cos[..., q0:, :], sin[..., q0:, :])
        k = _RKV(_rope(attn, k, cos, sin), attn.num_key_value_groups)
        w = torch.matmul(q, k.transpose(2, 3)) * attn.scaling
        j = torch.arange(S, device=w.device)
        i = torch.arange(q0, S, device=w.device)
        w = w.masked_fill(j[None, :] > i[:, None], float('-inf'))
        return torch.softmax(w, dim=-1, dtype=torch.float32).to(w.dtype)[0]

    @torch.no_grad()
    def run_prefix(seq, L_):
        cap = {}

        def mk(i):
            def hook(mod, args, kwargs):
                cap[i] = (args, kwargs)
                if i == L_:
                    raise _StopForward
            return hook
        hnd = [layers[i].register_forward_pre_hook(mk(i), with_kwargs=True) for i in range(L_ + 1)]
        try:
            thinker(inputs_embeds=seq, use_cache=False, return_dict=True)
        except _StopForward:
            pass
        finally:
            for h in hnd:
                h.remove()
        return cap

    def fuse(cum, sc_short):
        """msweep_ablation stage12 (PREC): obs, conf from the per-head cumulative attention; prior rank; fused score."""
        obs = pr(cum.sum(0)); conf = pr(cum.mean(0) / (cum.std(0) + 1e-8))
        prk = pr(sc_short)
        return conf * obs + (1 - conf) * prk

    def cum_rows(cap, s, mK):
        """Deployed Stage-2 observation: every prompt row after the audio (msweep obs_rows='text'), layers 0..L-1, summed
        over rows in the model dtype, accumulated per head in float64 (msweep_ablation.capture's arithmetic)."""
        cum = None
        for l in range(L):
            att = attn_rows_from(layers[l], cap[l], s + mK)
            x = att[:, :, s:s + mK].sum(dim=1).float().cpu().numpy()
            if cum is None:
                cum = np.zeros((x.shape[0], mK))
            cum += x
            del att
        return cum

    @torch.no_grad()
    def s2_eval(eN, sc, b, cells, room):
        """cells: [(name, r1, r2)]. One prefix per distinct shortlist, one replay per cell. Shortlist width and clamp are
        the harness's: K = max(1, int(N r2)); mK = min(N, max(K, round(N r1))), then max(K, min(mK, room)) with
        room = MAXPOS - max(prompt_len over the stream's questions) - 8, so every question sees the same shortlist."""
        N = int(eN.shape[0])
        groups = {}
        for name, r1, r2 in cells:
            K = max(1, int(N * r2))
            mK0 = min(N, max(K, int(round(N * r1))))
            mK = max(K, min(mK0, room))
            groups.setdefault(mK, []).append((name, r1, r2, K, mK0))
        out = {}
        for mK, lst in groups.items():
            idx1 = np.sort(np.argsort(sc)[-mK:])
            seq, s = splice(eN[idx1], b)
            S = int(seq.shape[1])
            base = {'mK': mK, 'S_prefix': S}
            if S > MAXPOS:
                for name, r1, r2, K, mK0 in lst:
                    out[name] = dict(base, v=None, err='context', K=K, mK_unclamped=mK0, clamped=bool(mK < mK0))
                continue
            cap = run_prefix(seq, L)
            score = fuse(cum_rows(cap, s, mK), sc[idx1])
            for name, r1, r2, K, mK0 in lst:
                ssel = np.argsort(score)[-K:]
                keep = sorted(list(range(s)) + [s + j for j in ssel.tolist()] + list(range(s + mK, S)))
                lg = ECV.replay_from_L(layers, lnorm, lm_head, cap[L][0], cap[L][1], L, keep, S, 1)[-1]
                out[name] = dict(base, v=[float(lg[c]) for c in CAND], err=None, K=K, mK_unclamped=mK0,
                                 clamped=bool(mK < mK0), S_keep=len(keep), layer_tokens=L * S + (NL - L) * len(keep))
            del cap; _empty()
        return out

    def rec_q(v, err, S, gold_letter, extra=None):
        d = {'v': v, 'err': err, 'S': S}
        if v is not None:
            d['pred'] = LET[int(np.argmax(v))]
            d['ok'] = d['pred'] == gold_letter
        else:
            d['ok'] = False
        if extra:
            d.update(extra)
        return d

    def arm_fixed(e_tokens, bases, tok_count=None):
        """A query-independent token set, asked every question in order, stopping at the first wrong (harness rule)."""
        qs, err = [], None
        for b in bases:
            v, err, S = ask_v(e_tokens, b)
            qs.append(rec_q(v, err, S, b['answer'].strip()[0]))
            if err or not qs[-1]['ok']:
                break
        return {'q': qs, 'ok': (not err) and len(qs) == len(bases) and all(x['ok'] for x in qs), 'err': err,
                'tok': int(e_tokens.shape[0]) if tok_count is None else tok_count, 'fwd': len(qs)}

    def arms_dep(eN, sc_u, bases, cells):
        """Deployed two-stage arms; the observation is query-dependent, so each question gets its own prefix."""
        res = {nm: {'q': [], 'ok': False, 'err': None, 'r1': r1, 'r2': r2} for nm, r1, r2 in cells}
        alive = list(cells)
        room = MAXPOS - max(prompt_len(b) for b in bases) - 8
        for b in bases:
            if not alive:
                break
            o = s2_eval(eN, sc_u, b, alive, room)
            nxt = []
            for nm, r1, r2 in alive:
                d = o[nm]
                q = rec_q(d['v'], d['err'], d['S_prefix'], b['answer'].strip()[0],
                          {k: d[k] for k in ('mK', 'K', 'mK_unclamped', 'clamped', 'S_keep', 'layer_tokens') if k in d})
                res[nm]['q'].append(q)
                if d['err']:
                    res[nm]['err'] = d['err']
                elif q['ok']:
                    nxt.append((nm, r1, r2))
            alive = nxt
        for nm, r1, r2 in cells:
            r = res[nm]
            r['ok'] = (not r['err']) and len(r['q']) == len(bases) and all(x['ok'] for x in r['q'])
            r['fwd'] = len(r['q'])
        return res

    wcache = {}

    def rw(ap):
        if ap not in wcache:
            wcache[ap] = read_wav(AM, ap)
        return wcache[ap]

    def build(bases, fillers, dur, needle_pos):
        lens = {ap: len(rw(ap)) for ap in {b['audio_path'] for b in bases} | {f['audio_path'] for f in fillers}}
        order, tgt_idx, used = plan_stream(lens, bases, fillers, dur, needle_pos)
        pre = sum(lens[x] for x in order[:tgt_idx]) if tgt_idx is not None else 0
        wav = np.concatenate([rw(x) for x in order])[:int(dur * 16000)]
        dup = any(u in {b['audio_path'] for b in bases} for u in used)
        return wav, pre, lens[bases[0]['audio_path']], order, used, dup

    def oracle_span(eN, pre, tlen, TPS):
        lo_t = int(pre / 16000 * TPS)
        hi_t = int((pre + tlen) / 16000 * TPS)
        return (lo_t, hi_t) if hi_t > lo_t else None

    def vote(eN, base, W):
        """Verbatim _vote over one-minute windows; windows under 64 tokens skipped; the most confident window answers."""
        bp, bc, nf, ntok = None, -1e9, 0, 0
        for w0 in range(0, eN.shape[0], W):
            seg = eN[w0:w0 + W]
            if seg.shape[0] < 64:
                continue
            pv, cv = ask_conf(seg, base)
            nf += 1; ntok += int(seg.shape[0])
            if pv is not None and cv > bc:
                bp, bc = pv, cv
        gold = base['answer'].strip()[0]
        return {'pred': bp, 'margin': bc, 'ok': bp == gold, 'fwd': nf, 'tok': ntok, 'W': int(W), 'err': None}

    def item_meta(key, sel, dur, pos, qi, bases, order, used, dup, N, TPS, extra=None):
        d = {'key': key, 'sel': sel, 'dur': dur, 'pos': pos, 'qi': qi, 'k': len(bases),
             'bases': [b['audio_path'] for b in bases], 'gold': [b['answer'].strip()[0] for b in bases],
             'order': order, 'fillers_used': used, 'dup': bool(dup), 'N': N, 'TPS': TPS,
             'prompt_len': [prompt_len(b) for b in bases]}
        if extra:
            d.update(extra)
        return d

    # ---- config fingerprint: a resumed run must be the same run
    code_md5 = md5_file(os.path.abspath(__file__))
    cfg = {'mode': a.mode, 'C': C, 'MAXPOS': MAXPOS, 'model_id': a.model_id, 'prior_sha1': a.prior_sha1,
           'code_md5': code_md5, 'chunk_s': CHUNK_S, 'smoke': bool(a.smoke)}
    inrun_dir = os.path.join(R, 'selftest')
    if a.mode in ('cal', 'long', 'multi'):
        ij = os.path.join(inrun_dir, 'inrun_prior.json'); inp = os.path.join(inrun_dir, 'inrun_prior.npy')
        if not (os.path.exists(ij) and os.path.exists(inp)):
            raise SystemExit('[inrun] selftest has not produced the in-run prior')
        meta_in = json.load(open(ij))
        if sha1_file(inp) != meta_in['sha1'] or meta_in['n_fit'] != C['n_fit']:
            raise SystemExit('[inrun] in-run prior file does not match its record')
        w_in = torch.from_numpy(np.load(inp))
        cfg['inrun_sha1'] = meta_in['sha1']
    if a.mode in ('long', 'multi'):
        if not a.picks:
            raise SystemExit('[picks] long/multi need --picks')
        pk = json.load(open(a.picks))
        TR = pk['transfer']
        cells_dep = [('dep_cons', float(TR['conservative']['r1']), float(TR['conservative']['r2'])),
                     ('dep_aggr', float(TR['aggressive']['r1']), float(TR['aggressive']['r2']))]
        r2_s1 = sorted({C['keep_printed'], cells_dep[0][2], cells_dep[1][2]})
        cfg['picks'] = {'file_sha1': sha1_file(a.picks), 'cells_dep': cells_dep, 'r2_s1u': r2_s1}
    fp = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    cj = os.path.join(MD, 'config.json')
    if os.path.exists(cj):
        old = json.load(open(cj))
        if old.get('fp') != fp:
            raise SystemExit(f'[resume] {cj} fingerprint {old.get("fp")} != this run {fp}: a changed config cannot resume')
    else:
        atomic_json(dict(cfg, fp=fp, started=time.strftime('%F %T %Z')), cj)
    print(f'[{a.mode}] config fingerprint {fp}', flush=True)

    def done(key):
        fn = os.path.join(ID, key + '.json')
        if not os.path.exists(fn):
            return False
        r = json.load(open(fn))
        if r.get('fp') != fp:
            raise SystemExit(f'[resume] {fn} has fingerprint {r.get("fp")} != {fp}')
        return True

    def save(key, rec):
        rec['fp'] = fp
        atomic_json(rec, os.path.join(ID, key + '.json'))

    # ================================================================== selftest
    if a.mode == 'selftest':
        if done('selftest'):
            print('[selftest] already done'); return
        t0 = time.time()
        # (1) the in-run prior: the harness's recipe; every failure fatal; n_fit must be C['n_fit']
        Xtr, ytr, fitlog = [], [], []
        for it in train[:C['n_fit']]:
            w = read_wav(AM, it['audio_path'])[:int(CHUNK_S * 16000)]
            e = encode(w)
            if e is None or e.shape[0] < 64:
                fitlog.append({'audio_path': it['audio_path'], 'skipped': 'harness rule: e is None or < 64 tokens'})
                continue
            gv = g_of(e[:1500])
            Xtr.append(e[:1500].float().cpu().numpy()); ytr.append((gv - gv.mean()) / (gv.std() + 1e-6))
            fitlog.append({'audio_path': it['audio_path'], 'n_tok_encoded': int(e.shape[0]), 'n_tok_used': int(min(1500, e.shape[0])),
                           'sec_read': round(len(w) / 16000, 3)})
        if len(Xtr) != C['n_fit']:
            raise SystemExit(f'[inrun] prior fit on {len(Xtr)} clips, expected {C["n_fit"]}')
        w_prior = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr))
        inp = os.path.join(inrun_dir, 'inrun_prior.npy')
        np.save(inp, w_prior.numpy())
        in_sha1 = sha1_file(inp)
        atomic_json({'sha1': in_sha1, 'n_fit': len(Xtr), 'dtype': str(w_prior.dtype), 'shape': list(w_prior.shape),
                     'recipe': 'longaudio_qa.py (563a9d2d) lines 149-164: first CHUNK_S s of items[:40], encode, g_of(e[:1500]), '
                               'z-score, ridge_fit; eager attention', 'chunk_s': CHUNK_S, 'clips': fitlog},
                    os.path.join(inrun_dir, 'inrun_prior.json'))
        print(f'prior fit on {len(Xtr)} clips; in-run prior sha1 {in_sha1}', flush=True)

        # (2) Self-test A (eager both sides): msweep_ablation.capture's rows vs the hand-rolled rows, same captured inputs
        it0 = train[0]
        _w = read_wav(AM, it0['audio_path'])[:int(C['st_sec'] * 16000)]
        _e = encode(_w)[:int(C['st_tok'])]
        N0 = int(_e.shape[0])
        sc0 = ridge_pred(w_u, _e.float().cpu().numpy())
        mK = max(1, int(round(N0 * C['st_short'])))
        idx1 = np.sort(np.argsort(sc0)[-mK:])
        seq, s = splice(_e[idx1], it0)
        S = int(seq.shape[1]); q0 = s + mK
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        with torch.no_grad():
            with ECV.LayerCapture(layers) as capt:
                out = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, output_attentions=True, return_dict=True)
        cap_e = capt.cap
        H = out.attentions[0].shape[1]
        cum_ref = np.zeros((H, mK))
        for l in range(L):                                       # msweep_ablation.capture, obs_rows='text', verbatim arithmetic
            cum_ref += out.attentions[l][0, :, slice(s + mK, None), s:s + mK].sum(dim=1).float().cpu().numpy()
        per_layer_maxabs = []
        for l in range(L):
            m_ = attn_rows_from(layers[l], cap_e[l], q0).float()
            r_ = out.attentions[l][0, :, q0:, :].float()
            per_layer_maxabs.append(float((m_ - r_).abs().max()))
            del m_, r_
        del out; _empty()
        cum_hr = cum_rows(cap_e, s, mK)
        score_ref = fuse(cum_ref, sc0[idx1]); score_hr = fuse(cum_hr, sc0[idx1])
        rk_A = float(np.corrcoef(pr(score_ref), pr(score_hr))[0, 1])
        ov_A = {}
        for f in C['st_fracs']:
            K = max(1, int(N0 * f))
            ov_A[str(f)] = len(set(np.argsort(score_ref)[-K:].tolist()) & set(np.argsort(score_hr)[-K:].tolist())) / K
        passA = rk_A >= 0.9999 and all(v >= 0.99 for v in ov_A.values())
        print(f'[selftest A] {S} tokens (N {N0}, shortlist {mK}, {S - q0} prompt rows after the audio): fused-score rank corr '
              f'{rk_A:.6f}; top-K overlap ' + ' '.join(f'{k}:{v:.4f}' for k, v in ov_A.items())
              + f'; max|manual - output_attentions| per layer ' + ' '.join(f'{x:.2e}' for x in per_layer_maxabs)
              + f' -> {"PASS" if passA else "FAIL"}', flush=True)
        K25 = max(1, int(N0 * 0.25))
        keep_ref = sorted(list(range(s)) + [s + j for j in np.argsort(score_ref)[-K25:].tolist()] + list(range(s + mK, S)))
        with torch.no_grad():
            lg_e = ECV.replay_from_L(layers, lnorm, lm_head, cap_e[L][0], cap_e[L][1], L, keep_ref, S, 1)[-1]
        v_e = [float(lg_e[c]) for c in CAND]
        # (3) Self-test B (report only): what this run does, the sdpa prefix, against the eager capture
        set_sdpa()
        cap_s = run_prefix(seq, L)
        cum_s = cum_rows(cap_s, s, mK)
        score_s = fuse(cum_s, sc0[idx1])
        rk_B = float(np.corrcoef(pr(score_ref), pr(score_s))[0, 1])
        ov_B = {}
        for f in C['st_fracs']:
            K = max(1, int(N0 * f))
            ov_B[str(f)] = len(set(np.argsort(score_ref)[-K:].tolist()) & set(np.argsort(score_s)[-K:].tolist())) / K
        keep_s = sorted(list(range(s)) + [s + j for j in np.argsort(score_s)[-K25:].tolist()] + list(range(s + mK, S)))
        with torch.no_grad():
            lg_se = ECV.replay_from_L(layers, lnorm, lm_head, cap_e[L][0], cap_e[L][1], L, keep_ref, S, 1)[-1]
            lg_ss = ECV.replay_from_L(layers, lnorm, lm_head, cap_s[L][0], cap_s[L][1], L, keep_s, S, 1)[-1]
        v_se = [float(lg_se[c]) for c in CAND]; v_ss = [float(lg_ss[c]) for c in CAND]
        del cap_s, cap_e; _empty()
        repB = {'score_rank_corr_vs_eager': rk_B, 'topK_overlap_vs_eager': ov_B,
                'letters_eager_prefix_eager_replay': v_e, 'letters_eager_prefix_sdpa_replay': v_se,
                'letters_sdpa_prefix_sdpa_replay (this run)': v_ss,
                'max_abs_letter_logit_diff (this run vs eager prefix, sdpa replay)': float(np.max(np.abs(np.array(v_ss) - np.array(v_se)))),
                'same_answer': bool(int(np.argmax(v_ss)) == int(np.argmax(v_e)))}
        print(f'[selftest B] sdpa prefix vs eager capture: score rank corr {rk_B:.6f}; top-K overlap '
              + ' '.join(f'{k}:{v:.4f}' for k, v in ov_B.items())
              + f"; letter logits max diff {repB['max_abs_letter_logit_diff (this run vs eager prefix, sdpa replay)']:.3f}, "
                f"same answer {repB['same_answer']} (report only)", flush=True)
        rec = {'key': 'selftest', 'pass': bool(passA),
               'A': {'clip': it0['audio_path'], 'sec': C['st_sec'], 'N': N0, 'shortlist': mK, 'S': S, 'rows_after_audio': S - q0,
                     'score_rank_corr': rk_A, 'topK_overlap': ov_A, 'maxabs_weights_per_layer': per_layer_maxabs,
                     'criterion': 'rank corr >= .9999 and every top-K overlap >= .99 (fatal)'},
               'B': repB, 'inrun_prior': {'sha1': in_sha1, 'n_fit': len(Xtr)}, 'sec': round(time.time() - t0, 1),
               'peak_gib': peak_gib()}
        save('selftest', rec)
        if not passA:
            raise SystemExit('[selftest A] the hand-rolled all-row Stage-2 rows do not reproduce msweep_ablation.capture')
        print(f'[selftest] done (peak allocated {peak_gib()} GiB)', flush=True)
        return

    # ================================================================== the long-audio modes: sdpa, as the harness
    set_sdpa()
    print('switched to sdpa for long-audio forwards (checked on every module config)', flush=True)

    if a.mode == 'cal':
        todo = [(dur, off, off + i) for dur in C['cal_durs'] for off in C['cal_offs'] for i in range(C['cal_n'])]
        PAIRS = pairs()
        for n_done, (dur, off, qi) in enumerate(todo):
            key = f'cal_d{int(dur)}_o{off}_i{qi:03d}'
            if done(key):
                continue
            t0 = time.time(); peak_reset()
            bases, fillers = select_sel(pool, SEL, qi, dur, 1)
            base = bases[0]; gold = base['answer'].strip()[0]
            wav, pre, tlen, order, used, dup = build(bases, fillers, dur, C['cal_pos'])
            eN = encode(wav); N = int(eN.shape[0]); TPS = N / dur
            eN_np = eN.float().cpu().numpy()
            sc_u = ridge_pred(w_u, eN_np)
            v, err, S = ask_v(eN, base)
            if err:
                raise SystemExit(f'[cal] {key}: full audio did not run ({err}, {S} positions); calibration needs it')
            rec = item_meta(key, 'sel', dur, C['cal_pos'], qi, bases, order, used, dup, N, TPS, {'offset': off})
            rec['full'] = rec_q(v, err, S, gold)
            cells = {}
            for r2 in C['R2']:
                K = max(1, int(N * r2))
                vv, ee, SS = ask_v(eN[np.sort(np.argsort(sc_u)[-K:])], base)
                cells[f's1u:{r2}'] = rec_q(vv, ee, SS, gold, {'K': K})
            o = s2_eval(eN, sc_u, base, [(f's2:{ck(r1, r2)}', r1, r2) for r1, r2 in PAIRS], MAXPOS - prompt_len(base) - 8)
            for nm, d in o.items():
                cells[nm] = rec_q(d['v'], d['err'], d['S_prefix'], gold,
                                  {k: d[k] for k in ('mK', 'K', 'mK_unclamped', 'clamped', 'S_keep', 'layer_tokens') if k in d})
            rec['cells'] = cells
            rec['sec'] = round(time.time() - t0, 1); rec['peak_gib'] = peak_gib()
            save(key, rec)
            print(f'[cal] {n_done + 1}/{len(todo)} {key} N {N} full {rec["full"]["pred"]} ({rec["sec"]} s, peak {rec["peak_gib"]} GiB)', flush=True)
            del eN; _empty()

    elif a.mode == 'long':
        todo = [('old', dur, pos, qi) for dur in C['long_durs'] for pos in C['long_pos'] for qi in range(C['long_n'])]
        todo += [('sel', dur, C['selx_pos'], C['selx_off'] + i) for dur in C['selx_durs'] for i in range(C['selx_n'])]
        for n_done, (sel, dur, pos, qi) in enumerate(todo):
            key = f'long_{sel}_d{int(dur)}_p{int(round(pos * 100)):02d}_q{qi:03d}'
            if done(key):
                continue
            t0 = time.time(); peak_reset()
            bases, fillers = (select_old(pool, qi, dur, 1) if sel == 'old' else select_sel(pool, SEL, qi, dur, 1))
            base = bases[0]
            wav, pre, tlen, order, used, dup = build(bases, fillers, dur, pos)
            arms = {}
            # (a) today's default: one processor call, everything past the extractor window discarded
            f1 = proc(text='x', audio=[wav], sampling_rate=16000, return_tensors='pt')
            e1 = thinker.get_audio_features(f1['input_features'].to(dev), feature_attention_mask=f1.get('feature_attention_mask'))
            if e1.dim() == 3:
                e1 = e1.reshape(-1, e1.shape[-1])
            arms['single'] = arm_fixed(e1, bases)
            del e1
            eN = encode(wav); N = int(eN.shape[0]); TPS = N / dur
            eN_np = eN.float().cpu().numpy()
            arms['full'] = arm_fixed(eN, bases)
            # oracle and voting under the harness-of-record semantics (old: Aug-11, nominal rate and fixed window;
            # SEL: needle_v2, measured rate), plus the other semantics where it differs (report only)
            tps_h, tps_x = (C['tps_nominal'], TPS) if sel == 'old' else (TPS, C['tps_nominal'])
            w_h = C['w_nominal'] if sel == 'old' else max(1, int(round(TPS * 60)))
            w_x = max(1, int(round(TPS * 60))) if sel == 'old' else C['w_nominal']
            sp_h, sp_x = oracle_span(eN, pre, tlen, tps_h), oracle_span(eN, pre, tlen, tps_x)
            arms['oracle'] = arm_fixed(eN[sp_h[0]:sp_h[1]], bases) if sp_h else {'err': 'nospan', 'ok': False, 'q': []}
            arms['oracle']['span'] = sp_h; arms['oracle']['tps'] = tps_h
            if sp_x != sp_h:
                arms['oracle_alt'] = arm_fixed(eN[sp_x[0]:sp_x[1]], bases) if sp_x else {'err': 'nospan', 'ok': False, 'q': []}
                arms['oracle_alt']['span'] = sp_x; arms['oracle_alt']['tps'] = tps_x
            arms['vote'] = vote(eN, base, w_h)
            if w_x != w_h:
                arms['vote_alt'] = vote(eN, base, w_x)
            # the printed 'Triage' row: Stage 1 only, the in-run prior, keep .25
            K = max(1, int(N * C['keep_printed']))
            sc_in = ridge_pred(w_in, eN_np)
            arms['tri_inrun_25'] = arm_fixed(eN[np.sort(np.argsort(sc_in)[-K:])], bases)
            # deployed: Stage 1 only (universal prior) and the two-stage picks
            sc_u = ridge_pred(w_u, eN_np)
            for r2 in r2_s1:
                K2 = max(1, int(N * r2))
                arms[f's1u_{r2}'] = arm_fixed(eN[np.sort(np.argsort(sc_u)[-K2:])], bases)
            arms.update(arms_dep(eN, sc_u, bases, cells_dep))
            rec = item_meta(key, sel, dur, pos, qi, bases, order, used, dup, N, TPS,
                            {'tgt_pre_samples': int(pre), 'tgt_len_samples': int(tlen)})
            rec['arms'] = arms; rec['sec'] = round(time.time() - t0, 1); rec['peak_gib'] = peak_gib()
            save(key, rec)
            print(f'[long] {n_done + 1}/{len(todo)} {key} N {N} ' + ' '.join(
                f'{k}:{int(bool(v.get("ok")))}' for k, v in arms.items()) + f' ({rec["sec"]} s, peak {rec["peak_gib"]} GiB)', flush=True)
            del eN; _empty()

    elif a.mode == 'multi':
        dur = C['multi_dur']
        todo = [(k, qi) for k in C['multi_ks'] for qi in range(C['multi_n'])]
        for n_done, (k, qi) in enumerate(todo):
            key = f'multi_k{k}_q{qi:03d}'
            if done(key):
                continue
            t0 = time.time(); peak_reset()
            bases, fillers = select_old(pool, qi, dur, k)
            wav, pre, tlen, order, used, dup = build(bases, fillers, dur, C['multi_pos'])
            eN = encode(wav); N = int(eN.shape[0]); TPS = N / dur
            eN_np = eN.float().cpu().numpy()
            arms = {'full': arm_fixed(eN, bases)}
            K = max(1, int(N * C['keep_printed']))
            sc_in = ridge_pred(w_in, eN_np)
            arms['tri_inrun_25'] = arm_fixed(eN[np.sort(np.argsort(sc_in)[-K:])], bases)
            grp = np.array_split(np.arange(N), K)
            arms['pool_25'] = arm_fixed(torch.stack([eN[gi].mean(0) for gi in grp if len(gi)]), bases)
            arms['trunc_25'] = arm_fixed(eN[:K], bases)
            sp = oracle_span(eN, pre, tlen, TPS)          # Aug-13 harness: measured rate, first needle's span
            arms['oracle'] = arm_fixed(eN[sp[0]:sp[1]], bases) if sp else {'err': 'nospan', 'ok': False, 'q': []}
            arms['oracle']['span'] = sp
            sc_u = ridge_pred(w_u, eN_np)
            for r2 in r2_s1:
                K2 = max(1, int(N * r2))
                arms[f's1u_{r2}'] = arm_fixed(eN[np.sort(np.argsort(sc_u)[-K2:])], bases)
            arms.update(arms_dep(eN, sc_u, bases, cells_dep))
            rec = item_meta(key, 'old', dur, C['multi_pos'], qi, bases, order, used, dup, N, TPS,
                            {'tgt_pre_samples': int(pre), 'tgt_len_samples': int(tlen)})
            rec['arms'] = arms; rec['sec'] = round(time.time() - t0, 1); rec['peak_gib'] = peak_gib()
            save(key, rec)
            print(f'[multi] {n_done + 1}/{len(todo)} {key} N {N} ' + ' '.join(
                f'{kk}:{int(bool(v.get("ok")))}' for kk, v in arms.items()) + f' ({rec["sec"]} s, peak {rec["peak_gib"]} GiB)', flush=True)
            del eN; _empty()

    n = len([f for f in os.listdir(ID) if f.endswith('.json')])
    want = expected_count(a.mode)
    print(f'[{a.mode}] items on disk {n}, expected {want}', flush=True)
    if n != want:
        raise SystemExit(f'[{a.mode}] short count {n} != {want}')


if __name__ == '__main__':
    main()
