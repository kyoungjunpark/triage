"""ASR 3-tier stage decomposition (teacher-forced GT token-accuracy).

Metric = teacher-forced GT token-accuracy (fraction of GT transcript tokens the compressed
model predicts correctly given the GT prefix). full = full-audio token-acc.
Stages per (r1,r2): full / random(K) / Stage-1 mK / Stage-1 K / Stage-1+2 (L=2 PREC).

Reuses asr_nll (LibriSpeech loader, GT teacher-forced build) + early_cut_validate (capture-replay).
Run: python msweep_ablation_asr.py --bench librispeech --model_id $MODEL_DIR --n_train 50 --n_test 80
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker
from probe_learnability import ridge_fit, ridge_pred
from ibm_baselines import uniform_pool
from asr_nll import load_ls, build_asr
from multiling_s2tt import load_lang, decode
import early_cut_validate as ECV

# Only the two languages Qwen2.5-Omni publishes FLEURS numbers for (zh 3.2 / en 5.4). de/es/fr
# have no published anchor for this model and, measured, it answered ~34% of those clips with an
# English translation -- constant WER 1.4-1.9 that drowns out the selector comparison. Keeping
# zh+en preserves a genuine multilingual claim (different script) with a verifiable anchor.
# Overridable per run: zh and en have to be reported separately (zh is scored by CER, and the
# model's chat-mode failure rate differs by an order of magnitude between them), so mixing
# them into one mean is not meaningful.
# Default en_us, as asr_full_matrix_rb._rb_all_rows. With 'en_us,cmn_hans_cn', rows are appended
# language by language and the caller takes train first, so train is all English and test mixed.
FLEURS_LANGS = [x for x in os.environ.get('AA_FLEURS_LANGS', 'en_us').split(',') if x]


def load_bench(bench, n):
    # Rows carry their language. Without it the ASR prompt cannot name a target language, and
    # Qwen answers a bare "transcribe this" by TRANSLATING roughly a third of non-English clips
    # into English -- those clips score WER 1.4-1.9 no matter how the audio is compressed, which
    # swamps the selector comparison.
    if bench == 'librispeech':
        return [(w, t, 'en_us') for (w, t) in load_ls(n)]
    if bench == 'fleurs':
        per = n // len(FLEURS_LANGS) + 1
        rows = []
        for lg in FLEURS_LANGS:
            for (_i, au, tx) in load_lang(lg, per):
                rows.append((decode(au), tx, lg))
        return rows[:n]
    raise ValueError(bench)

RESULTS_DIR = os.environ.get("RESULTS_DIR", "./audio_attn/results")
# ASR is information-dense -> needs higher keep; sweep to pick tiers
OP = {'r50': (0.85,0.50), 'r35': (0.85,0.35), 'r25': (0.85,0.25)}


def pr(x):
    return np.argsort(np.argsort(x)).astype(float) / max(len(x) - 1, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bench', default='librispeech')
    p.add_argument('--model_id', required=True)
    p.add_argument('--arch', default='qwen2_5')
    p.add_argument('--device', default='cuda')
    p.add_argument('--n_train', type=int, default=50)
    p.add_argument('--n_test', type=int, default=80)
    p.add_argument('--L', type=int, default=2)
    p.add_argument('--max_sec', type=float, default=None,
                   help='truncate waveform to <= max_sec s (OOM guard for 30B long utterances)')
    p.add_argument('--ops', default='', help='override operating points: "tier:r1,r2;tier:r1,r2"')
    a = p.parse_args()
    dev = a.device
    rng = np.random.default_rng(0)
    if a.ops.strip():
        ops = {}
        for part in a.ops.split(';'):
            tier, rr = part.split(':')
            r1, r2 = (float(x) for x in rr.split(','))
            ops[tier.strip()] = (r1, r2)
    else:
        ops = OP

    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn='eager')
    core, layers, norm, lm_head = ECV.get_core(thinker)
    nlayers = len(layers)
    rows = load_bench(a.bench, a.n_train + a.n_test + 10)
    train = rows[:a.n_train]; test = rows[a.n_train:a.n_train + a.n_test]
    print(f"bench={a.bench} rows={len(rows)} train={len(train)} test={len(test)} L={a.L}", flush=True)

    @torch.no_grad()
    def full_pass(wav, tx):
        inp, Lgt = build_asr(proc, wav, tx, dev, arch=a.arch, max_sec=a.max_sec)
        ids = inp['input_ids'][0]; ap = (ids == audio_tok).nonzero(as_tuple=True)[0]
        s, e = int(ap[0]), int(ap[-1]) + 1
        out = thinker(**inp, output_attentions=True, use_cache=False, return_dict=True)
        g = torch.zeros(e - s, device=dev)
        for att in out.attentions:
            g += att[0, :, -Lgt:, s:e].sum(dim=(0, 1)).float()
        enc = thinker.get_audio_features(inp['input_features'],
                                         feature_attention_mask=inp.get('feature_attention_mask'))
        return inp, ids, s, e, Lgt, enc, g.cpu().numpy(), ids[-Lgt:]

    # ---- train Stage-1 prior on ASR g ----
    Xtr, ytr = [], []
    for wav, tx in train:
        try:
            _, _, s, e, Lgt, enc, g, _ = full_pass(wav, tx)
            Xtr.append(enc.float().cpu().numpy()); ytr.append((g - g.mean()) / (g.std() + 1e-6))
        except Exception as ex:
            torch.cuda.empty_cache(); print(f"  train err {str(ex)[:70]}", flush=True)
    w = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr))
    print(f"prior trained on {len(Xtr)} clips", flush=True)

    CFG = ['full', 'random', 'pool', 'oracle', 'stage1mK', 'stage1K', 'stage12']
    stage12_mode = ['replay']  # falls back to 'reforward' if replay errors on MoE
    out = {'bench': a.bench, 'arch': a.arch, 'ops': ops, 'L': a.L, 'max_sec': a.max_sec,
           'grid': {}}
    for op, (r1, r2) in ops.items():
        res = {c: {'acc': []} for c in CFG}
        nseen = 0
        for ti, (wav, tx) in enumerate(test):
            try:
                inp, ids, s, e, Lgt, enc, g, gt_ids = full_pass(wav, tx)
                N = e - s
                embeds = thinker.get_input_embeddings()(ids)
                sc = ridge_pred(w, enc.float().cpu().numpy())
                K = max(1, int(N * r2)); mK = min(N, max(K, int(N * r1)))
                gt = gt_ids  # [Lgt]

                def acc_tail(tail_logits):  # tail has >=Lgt+1 positions
                    lp = tail_logits[-Lgt - 1:-1]
                    return float((lp.argmax(-1) == gt).float().mean())

                def fresh(sel):
                    se = enc[np.sort(sel)]
                    seq = torch.cat([embeds[:s], se, embeds[e:]], 0).unsqueeze(0)
                    am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
                    lg = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False,
                                 return_dict=True).logits[0]
                    return acc_tail(lg)

                def rc(c, v):
                    res[c]['acc'].append(v)

                # full (teacher-forced full audio)
                lgf = thinker(**inp, use_cache=False, return_dict=True).logits[0]
                rc('full', acc_tail(lgf))
                for _ in range(2):
                    rc('random', fresh(rng.permutation(N)[:K]))
                rc('oracle', fresh(np.argsort(g)[-K:]))
                pe = uniform_pool(enc, K).to(embeds.dtype)
                seqp = torch.cat([embeds[:s], pe, embeds[e:]], 0).unsqueeze(0)
                amp = torch.ones(seqp.shape[:2], dtype=torch.long, device=dev)
                lgp = thinker(inputs_embeds=seqp, attention_mask=amp, use_cache=False, return_dict=True).logits[0]
                rc('pool', acc_tail(lgp))
                rc('stage1K', fresh(np.argsort(sc)[-K:]))
                idx1 = np.array(sorted(np.argsort(sc)[-mK:].tolist()))
                rc('stage1mK', fresh(idx1))

                # stage12: shortlist -> L PREC cut to K
                tlen = ids.shape[0] - e
                S = s + mK + tlen
                seqm = torch.cat([embeds[:s], enc[idx1], embeds[e:]], 0).unsqueeze(0)
                amm = torch.ones(seqm.shape[:2], dtype=torch.long, device=dev)
                with ECV.LayerCapture(layers) as capt:
                    outm = thinker(inputs_embeds=seqm, attention_mask=amm, use_cache=False,
                                   output_attentions=True, return_dict=True)
                cap = capt.cap; H = outm.attentions[0].shape[1]
                cum = np.zeros((H, mK))
                for l in range(a.L):
                    cum += outm.attentions[l][0, :, -Lgt:, s:s + mK].sum(dim=1).float().cpu().numpy()
                obs = pr(cum.sum(0)); conf = pr(cum.mean(0) / (cum.std(0) + 1e-8)); prk = pr(sc[idx1])
                score = conf * obs + (1 - conf) * prk
                ssel = np.argsort(score)[-K:]
                # faithful mid-prefill replay of layers[L:] on the captured layer-L input;
                # on the MoE (30B) this can fail -> fall back to select+reforward (same top-K
                # audio tokens, re-embedded and re-run full depth), recording stage12_mode.
                if stage12_mode[0] == 'replay':
                    try:
                        keep = sorted(list(range(s)) + [s + j for j in ssel.tolist()]
                                      + list(range(s + mK, S)))
                        aL, kL = cap[a.L]
                        lg12 = ECV.replay_from_L(layers, norm, lm_head, aL, kL, a.L, keep, S, Lgt + 1)
                        rc('stage12', acc_tail(lg12))
                    except Exception as _rex:
                        stage12_mode[0] = 'reforward'
                        print(f"  stage12 replay failed ({str(_rex)[:60]}) -> select+reforward", flush=True)
                if stage12_mode[0] == 'reforward':
                    rc('stage12', fresh(idx1[np.sort(ssel)]))
                nseen += 1
                if nseen % 10 == 0:
                    print(f"  {op} {nseen}/{len(test)} (N={N})", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); continue
            except Exception as ex:
                torch.cuda.empty_cache(); print(f"  {op} item {ti} err {str(ex)[:80]}", flush=True)

        def ms(v):
            v = np.array(v); return float(v.mean()), float(v.std() / max(len(v) ** 0.5, 1))
        print(f"\n==== ASR ABLATION {a.bench} :: {op} r1={r1} r2={r2} (n={nseen}) ====")
        out['grid'][op] = {}
        for c in CFG:
            m, se = ms(res[c]['acc'])
            print(f"  {c:9s} tokacc {m:.3f}±{se:.3f}")
            out['grid'][op][c] = {'acc': m, 'acc_se': se}
    out['stage12_mode'] = stage12_mode[0]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if a.arch == 'qwen3':
        fname = f"ablnamed_asr_qwen3_{a.bench}.json"
    else:
        fname = f"ablation_asr_{a.bench}.json"
    json.dump(out, open(f"{RESULTS_DIR}/{fname}", 'w'), indent=2)
    print(f"saved {fname} (stage12_mode={stage12_mode[0]})")


if __name__ == '__main__':
    main()
