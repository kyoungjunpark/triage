#!/usr/bin/env python3
"""SpeechPrune (Lin et al., ICME 2025, arXiv 2412.12009) as a matched-K baseline on the MCQ grid.

Implemented from the paper's equations (Sec. III-B), since no code is released:
  Phase 1 (Eq. 4-9). F = cos(S, T): S the N speech-token embeddings entering the LM (the encoder/projector
    output), T the input embeddings of the real text query only (question + options + instruction; no system
    prompt, no special tokens). Frames of f tokens = one second of audio. Frame score F^_i = sum_j mean_L F;
    p = softmax(F^); n_i = floor(N_p1 * p_i); in each frame the top-n_i tokens by mean similarity survive.
  Phase 2 (Eq. 10-13). First LM layer: (W_Q^b, W_K^b, S^b) = sign(W_Q, W_K, S_p1); Q' = S^b W_Q^b,
    K' = S^b W_K^b (per head, GQA keys repeated); A = softmax(Q'K'^T / sqrt(d_k)); keep the top-k by
    mean(A, axis=1). The paper's axis=1 of a [B, N, N] tensor is the mean over queries, i.e. the attention each
    token receives (a mean over keys would be constant 1/N after the softmax). Heads are averaged.
Choices the paper leaves open, fixed here before any result was seen:
  - Budgets: phase 1 keeps the same shortlist Triage keeps (mK = r1 N), phase 2 the same final K = r2 N. The
    paper's own setup keeps 750 tokens after phase 1; matching our shortlist is the like-for-like analogue.
  - n_i is capped at the frame's size; tokens a cap or the floor leaves unspent go to the best remaining tokens by
    mean similarity, so every selector keeps exactly mK (phase 1) and K (phase 2), as the grid requires.
  - Biases, RMSNorm and RoPE are not in Eq. 10-12 and are left out.
  - Voxtral pads to whole 30-s windows; frames cover the valid span only (the rule bin coverage uses), and padding
    tokens are used only if K exceeds the valid tokens.
Arms: full and stage1 (optionally checked item by item against a given per-item file, --printed); sp (both phases)
and sp1 (phase 1 alone, straight to K, the paper's own ablation). Answered by a fresh forward like every
encoder-side baseline in the grid. Harness modules imported unchanged.
Phi-4 copy: layer 0 has one fused qkv_proj under the speech LoRA; phase 2 signs the
effective speech-adapted weight W = W_base + s * B_speech A_speech (the weight the model actually uses on audio) and
splits it Q | K | V by rows. Query text = phi4 build_seq string (same as Voxtral). No padding: n_valid = N.
"""
from __future__ import annotations
import os, sys, json, argparse, hashlib, time, traceback, math
import numpy as np
import torch

# pin the overlay's msweep_mcq (complete-set split) before the release modules can
# import their own copy; lib/ modules put their dir first on sys.path.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('msweep_mcq', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'msweep_mcq.py'))
_mm = _ilu.module_from_spec(_spec); sys.modules['msweep_mcq'] = _mm; _spec.loader.exec_module(_mm)
assert hasattr(_mm, 'load_mmau05'), 'overlay msweep_mcq not loaded'
import msweep_ablation as MA                     # unchanged harness
from msweep_ablation import choice_p, LOADERS
from msweep_mcq import build_seq, check_split, standard_split, LETTERS
from probe_learnability import ridge_pred
from model_loader import load_thinker
import early_cut_validate as ECV

TOK_PER_SEC_VOXTRAL = 12.5                       # Voxtral audio tokens per second: 375 tokens per 30-s window


def _anon_argv(argv):
    """argv as one string, absolute paths reduced to their basename (results stay anonymous)."""
    def _one(t):
        k, eq, v = t.partition('=') if t.startswith('--') else ('', '', t)
        if v.startswith(('/', '~')):
            v = os.path.basename(v.rstrip('/')) or v
        return k + eq + v
    return ' '.join(_one(t) for t in argv)


def sha1(p, n=12):
    with open(p, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()[:n]


def md5(p):
    with open(p, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def query_text(item, arch):
    """The real text query each arch's build_seq puts in the prompt (msweep_mcq.build_seq, verbatim strings)."""
    optstr = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(item["opts"]))
    if arch in ('voxtral', 'phi4'):
        return (f"Listen to the audio and answer the question.\n{item['q']}\n{optstr}\n"
                "Answer with the letter of the correct option only.")
    return f"{item['q']}\n{optstr}\nAnswer with the letter of the correct option."


def _fill(chosen, score, pool, n):
    """Top up `chosen` to n from `pool` (ordered candidate indices) by descending score."""
    if len(chosen) >= n:
        return chosen
    used = set(chosen)
    for j in sorted(pool, key=lambda j: -score[j]):
        if j not in used:
            chosen.append(j); used.add(j)
            if len(chosen) == n:
                break
    return chosen


def phase1(simtok, n_valid, f, n_keep):
    """Eq. 5-9 over the valid span [0, n_valid); returns n_keep indices (sorted)."""
    valid = list(range(n_valid))
    if n_keep >= n_valid:
        return np.array(_fill(valid[:], simtok, range(len(simtok)), n_keep)[:n_keep] if n_keep > n_valid else valid)
    m = math.ceil(n_valid / f)
    Fh = np.array([simtok[i * f:min((i + 1) * f, n_valid)].sum() for i in range(m)])
    p = np.exp(Fh - Fh.max()); p = p / p.sum()
    out = []
    for i in range(m):
        lo, hi = i * f, min((i + 1) * f, n_valid)
        ni = min(int(np.floor(n_keep * p[i])), hi - lo)
        if ni > 0:
            loc = np.argsort(-simtok[lo:hi])[:ni]
            out.extend(int(lo + x) for x in loc)
    out = _fill(out, simtok, valid, n_keep)
    return np.array(sorted(out[:n_keep]))


@torch.no_grad()
def phi4_qk(attn_mod, nh, nkv, hd):
    """Effective speech-adapted fused qkv weight, split into (W_Q, W_K)."""
    m = attn_mod.qkv_proj
    W = m.base_layer.weight.float()
    if hasattr(m, 'lora_A') and 'speech' in m.lora_A:
        W = W + m.scaling['speech'] * (m.lora_B['speech'].weight.float() @ m.lora_A['speech'].weight.float())
    else:
        raise SystemExit('[phi4] speech LoRA missing on layer-0 qkv_proj')
    return W[:nh * hd], W[nh * hd:nh * hd + nkv * hd]


def phase2_scores(attn_mod, S1, nh, nkv, hd, WQK=None):
    """Eq. 10-13: received attention under 1-bit Q/K, averaged over heads. S1 [m, D] (LM input space)."""
    Sb = torch.sign(S1.float())
    if WQK is not None:
        Wq, Wk = (torch.sign(x) for x in WQK)
    else:
        Wq = torch.sign(attn_mod.q_proj.weight.float()); Wk = torch.sign(attn_mod.k_proj.weight.float())
    Q = (Sb @ Wq.T).view(-1, nh, hd).transpose(0, 1)            # [nh, m, hd]
    K = (Sb @ Wk.T).view(-1, nkv, hd).transpose(0, 1)           # [nkv, m, hd]
    rep = nh // nkv
    recv = torch.zeros(S1.shape[0], device=S1.device)
    for h in range(nh):
        A = torch.softmax((Q[h] @ K[h // rep].T) / math.sqrt(hd), dim=-1)
        recv += A.mean(0)
    return (recv / nh).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bench', default='mmsu', choices=('mmsu', 'dream', 'race'))
    p.add_argument('--model_id', required=True)
    p.add_argument('--arch', default='qwen2_5', choices=('qwen2_5', 'qwen3', 'voxtral', 'phi4'))
    p.add_argument('--data_root', required=True)
    p.add_argument('--prior_npy', required=True)
    p.add_argument('--prior_sha1', required=True)
    p.add_argument('--printed', default='', help='optional: per-item results to check full and stage1 against')
    p.add_argument('--arms', default='full,stage1,sp,sp1', help='subset of full,stage1,sp,sp1')
    p.add_argument('--ops', required=True)
    p.add_argument('--n_train', type=int, default=400)
    p.add_argument('--n_test', type=int, default=400)
    p.add_argument('--max_sec', type=float, default=0.0)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    dev = 'cuda'
    check_split(a.bench, a.n_train, a.n_test)
    ops = {}
    for part in a.ops.split(';'):
        tier, rr = part.strip().split(':'); r1, r2 = (float(x) for x in rr.split(',')); ops[tier] = (r1, r2)
    if sha1(a.prior_npy, 40) != a.prior_sha1:
        raise SystemExit(f'[prior] sha1 {sha1(a.prior_npy, 40)} != {a.prior_sha1}')
    w = torch.as_tensor(np.load(a.prior_npy), dtype=torch.float32)   # ridge_pred does torch @ w
    pp = json.load(open(a.printed))['peritem'] if a.printed else {}
    for op in (ops if a.printed else ()):
        if op not in pp:
            raise SystemExit(f'[printed] op {op} missing')
    train, test = standard_split(a.bench, a.data_root, LOADERS)
    if a.max_sec and a.max_sec > 0:
        lim = int(a.max_sec * 16000)
        for it in train + test:
            if len(it['wav']) > lim:
                it['wav'] = it['wav'][:lim]
    here = os.path.dirname(os.path.abspath(MA.__file__))
    meta = {'utc_start': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'argv': _anon_argv(sys.argv[1:]), 'ops': ops, 'n_fit': len(train), 'n_reserve': len(test),
            'prior_md5': md5(a.prior_npy), 'printed_md5': (md5(a.printed) if a.printed else None),
            'code_md5': {m: md5(sys.modules[m].__file__) for m in   # release layout: modules in several dirs
                         ('msweep_ablation', 'msweep_mcq', 'probe_learnability', 'model_loader', 'early_cut_validate')},
            'wrapper_md5': md5(os.path.abspath(__file__)), 'torch': torch.__version__}
    if os.environ.get('AA_FULLSET') == '1':   # every item of this shard, tagged
        meta['rb_items'] = [{k: it.get(k) for k in ('rb_key', 'rb_in_fit', 'rb_fit_audio', 'rb_fit_article', 'task', 'subcat', 'rb_gold_rule', 'rb_n_dedup')}
                            for it in test]
        meta['rb_shard'] = os.environ.get('AA_RB_SHARD') or os.environ.get('AA_SHARD', '')
        a.n_test = len(test)
    print(f'[speechprune] {a.arch} {a.bench} fit {len(train)} reserve {len(test)} ops {ops}', flush=True)

    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn='eager')
    core, layers, norm, lm_head = ECV.get_core(thinker)
    att0 = layers[0].self_attn
    WQK = None
    if a.arch == 'phi4':
        cfg = thinker.config.get_text_config() if hasattr(thinker.config, 'get_text_config') else thinker.config
        nh = cfg.num_attention_heads; nkv = cfg.num_key_value_heads; hd = cfg.hidden_size // nh
        WQK = phi4_qk(att0, nh, nkv, hd)
        assert att0.qkv_proj.base_layer.weight.shape[0] == (nh + 2 * nkv) * hd
    else:
        hd = getattr(att0, 'head_dim', None) or thinker.config.get_text_config().head_dim
        nh = att0.q_proj.weight.shape[0] // hd; nkv = att0.k_proj.weight.shape[0] // hd
    meta['phase2'] = {'head_dim': hd, 'n_heads': nh, 'n_kv': nkv}
    print(f'[speechprune] layer-0 heads {nh} kv {nkv} head_dim {hd}', flush=True)
    emb_tab = thinker.get_input_embeddings()
    tok = proc.tokenizer

    @torch.no_grad()
    def fresh(pf, sel_enc, tr):
        seq = torch.cat([pf, sel_enc, tr], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        return thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, return_dict=True).logits[0, -1]

    ARMS = [c for c in a.arms.split(',') if c]
    assert set(ARMS) <= {'full', 'stage1', 'sp', 'sp1'}, ARMS
    res = {op: {c: {} for c in ARMS} for op in ops}
    diag = {}
    errors = []
    n_done = 0
    t0 = time.time()

    def flush(final=False):
        out = {'meta': meta, 'n_done': n_done, 'final': final, 'peritem': res, 'diag': diag, 'errors': errors}
        tmp = a.out + '.tmp'
        json.dump(out, open(tmp, 'w')); os.replace(tmp, a.out)

    if os.path.exists(a.out):   # resume from this run's own last flush
        try:
            _pv = json.load(open(a.out))
            if not _pv.get('final') and _pv.get('meta', {}).get('rb_shard') == meta.get('rb_shard'):
                for op in ops:
                    for c in ARMS:
                        res[op][c] = {int(k): v for k, v in _pv['peritem'].get(op, {}).get(c, {}).items()}
                diag.update({int(k): v for k, v in _pv.get('diag', {}).items()})
                errors.extend(_pv.get('errors', [])); n_done = int(_pv.get('n_done', 0))
                print(f'[speechprune] resume: {n_done} items from {a.out}', flush=True)
        except Exception as _e:
            print('[speechprune] resume failed', str(_e)[:80], flush=True)
    target = a.limit or a.n_test
    for ti, it in enumerate(test):
        if n_done >= target:
            break
        if ti in diag and all(ti in res[op][c] for op in ops for c in ARMS):
            continue
        try:
            with torch.no_grad():
                pf, enc, tr, s, cids = build_seq(proc, thinker, audio_tok, it, dev, a.arch)
                N = enc.shape[0]; letters = list(cids.keys())
                dur = len(it['wav']) / 16000.0
                if a.arch == 'voxtral':
                    n_valid = int(min(N, math.ceil(dur * TOK_PER_SEC_VOXTRAL)))
                    f = int(round(TOK_PER_SEC_VOXTRAL))
                else:
                    n_valid = N
                    f = max(1, int(round(N / max(dur, 1e-6))))
                qids = torch.tensor(tok(query_text(it, a.arch), add_special_tokens=False)['input_ids'],
                                    dtype=torch.long, device=dev)
                T = emb_tab(qids).float()
                Sn = torch.nn.functional.normalize(enc.float(), dim=-1)
                Tn = torch.nn.functional.normalize(T, dim=-1)
                simtok = (Sn @ Tn.T).mean(1).cpu().numpy()          # mean over text tokens, per speech token
                sc = ridge_pred(w, enc.float().cpu().numpy())
                full_lg = fresh(pf, enc, tr)
                diag[ti] = {'N': int(N), 'n_valid': int(n_valid), 'f': f, 'L_text': int(len(qids))}
                for op, (r1, r2) in ops.items():
                    _NB = n_valid if os.environ.get('AA_RB_REALTOK') else N   # budget over the real-audio tokens
                    K = max(1, int(_NB * r2)); mK = min(_NB, max(K, int(_NB * r1)))

                    def rec(c, lg):
                        q = choice_p(lg, cids); pa = int(q.argmax())
                        res[op][c][ti] = 1.0 if letters[pa] == it['gold'] else 0.0
                    if 'full' in ARMS: rec('full', full_lg)
                    if 'stage1' in ARMS: rec('stage1', fresh(pf, enc[np.sort(np.argsort(sc)[-K:])], tr))
                    if 'sp' in ARMS:
                        i1 = phase1(simtok, n_valid, f, mK)
                        s2 = phase2_scores(att0, enc[i1], nh, nkv, hd, WQK)
                        isp = np.sort(i1[np.argsort(-s2)[:K]])
                        rec('sp', fresh(pf, enc[isp], tr))
                    if 'sp1' in ARMS: rec('sp1', fresh(pf, enc[phase1(simtok, n_valid, f, K)], tr))
            n_done += 1
            if n_done % 20 == 0:
                flush()
                msg = ' '.join(f"{op}:" + '/'.join(f"{c} {np.mean(list(res[op][c].values())):.3f}" for c in ARMS)
                               for op in ops)
                print(f'  {n_done}/{target} {(time.time() - t0) / 60:.1f} min {msg}', flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f'  item {ti} OOM -- fatal (every item must be scored)', flush=True)
            flush(); raise
        except Exception:
            tb = traceback.format_exc()
            print(f'  item {ti} err\n{tb}', flush=True)
            errors.append({'ti': ti, 'tb': tb[-800:]}); torch.cuda.empty_cache()

    meta['utc_end'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta['minutes'] = (time.time() - t0) / 60
    meta['peak_alloc_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
    repro = {}
    for op in ops:
        repro[op] = {}
        for c in ([x for x in ('full', 'stage1') if x in ARMS] if pp else ()):
            mine = res[op][c]
            src = pp[op].get(c) or {}   # same arm only: 'nocut' is the Stage-1 shortlist, not full audio
            pr_ = {int(k): v for k, v in src.items()}
            common = sorted(set(mine) & set(pr_))
            repro[op][c] = {'n_mine': len(mine), 'n_common': len(common),
                            'n_identical': sum(1 for k in common if mine[k] == pr_[k])}
        repro[op]['acc'] = {c: float(np.mean(list(res[op][c].values()))) if res[op][c] else None for c in ARMS}
    meta['repro'] = repro
    flush(final=True)
    print('[speechprune] DONE', json.dumps(repro, indent=1), flush=True)
    if errors:
        sys.exit(3)


if __name__ == '__main__':
    main()
