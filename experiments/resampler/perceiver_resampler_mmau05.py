"""The trained resampler of App. E.2 against the prior, on MMAU-v05.15.25 speech items.

It imports the Perceiver module perceiver_resampler.py and sets:

  1. Data. MMAU-v05.15.25 test-mini through the overlay's msweep_mcq.load_mmau05 (official
     mmau-test-mini.json joined with gamma-lab-umd/MMAU-test-mini audio; choices deduplicated, gold by the
     overlay's rule), task == 'speech' only (333 items), split by mmau05_split.speech_split: one numpy
     default_rng(--split_seed 0) permutation of the speech items in rb_key order, the first 120 to train both
     the Perceiver and the ridge, the next 150 to score, 63 unused. Each item becomes an MRec, so build() /
     MRec.prompt() / answer_letter() and the letter metric are those of perceiver_resampler.py.
  2. Data gates. The loaded split against mmau05_speech_split.tsv (written from the json by mmau05_split.py:
     key, role, gold, option count, question sha1) and against --expect_split_sha1 -> exit 6 on any mismatch.
     The manifest was built from mmau-test-mini.json (sha256 9f18fda9...cb3b8d904cf1c,
     md5 44d2a892a30a59dc13a4f9a95d4d130c) with numpy 2.0.2. The run records the json's sha256; if the gate
     fails, diff the two jsons before regenerating anything.
     --expect_full_correct defaults to -1 (recorded, not gated).
  3. Seeded Perceiver init: torch.manual_seed(--init_seed, default 0) immediately before the module is built
     The schedule (random.Random(0)), the hyperparameters and the keeps are fixed.
  4. Defaults: the check arm linear_select_last4 is off (--legacy_g_last ''). universal_select (the
     deployed release prior, zero-shot) stays on when --prior_npy is given; it is context, not a comparator.
  5. Checkpoints carry the split sha1 and the init seed, and a resume refuses a mismatch (exit 9).
  6. Logging: the loss prints with %.4g. F.kl_div(..., reduction='batchmean') on a 1-D logit vector divides
     by its length, the 151,936-token vocabulary, so the logged value is small (AdamW is nearly invariant to
     that scale; grad clip 1.0 never binds).

Fixed settings: Qwen2.5-Omni-3B thinker in bf16 with eager attention; n_train 120, n_test
150; 4,000 steps; lr 1e-4; dz 512, nq 256, 2 layers (8,536,576 parameters); batch 1; KL(student last-position
logits || full-audio teacher), AdamW, grad clip 1.0; keeps .10/.25/.50, k = max(1, int(N*keep)); the primary
ridge (linear_select, 2,049 parameters, lam 10) fitted on the same 120 training clips to the audio-row target
(clip_enc_g(..., 'audio')); uniform pooling; argmax over the letter logits A-F against the gold letter; for the
Perceiver against every other arm, the paired accuracy difference over the 150 items, a 95% paired bootstrap
interval (10,000 resamples, seed 0) and an exact McNemar p.

RUN on one GPU with >= 25 GB free, the overlay first on PYTHONPATH (the README has the full command).
--data_only is a CPU-only pre-flight of the data, split, manifest, module md5 and prior sha1, with no model:

    python perceiver_resampler_mmau05.py --data_only --manifest mmau05_speech_split.tsv \
        --expect_split_sha1 2b576f85db4692143a0dbb861f18f00c47133b08 --prior_npy qwen2_5_omni_3b.npy

  The model is $AA_M3B, the default of --model_id. --init_seed 0 is the primary run. Seeds 1 and 2 (different
  --ckpt/--out names) check the variance across initialisations. A killed run
  resumes from its checkpoint with the same command (it loses at most 499 steps).

RUNTIME. About 25-35 min per seed on one A100 (about 18 min of it for the 4,000 steps; peak about 13 GB): load_mmau05 also decodes the 667 non-speech v05 clips before the filter. MMAU clips run to about
30 s, so the peak should stay near 13 GB (--mem_frac 0.30 = 24 GB is a cap, not a need).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mmau05_split as SPL                                       # noqa: E402

PRINTED = {"source": "MMAU-mini AudioBench copy @db5fcbf6, first 270 rows "
                     "(train 96 sound + 24 speech, test 150 speech). Different data: a reference, not a gate.",
           "n": 150, "full": 0.5266666666666666,
           "perceiver": [0.36, 0.5533333333333333, 0.54],
           "linear_select": [0.5333333333333333, 0.5133333333333333, 0.5133333333333333],
           "uniform_pool": [0.31333333333333335, 0.42, 0.4866666666666667],
           "resampler_params": 8536576, "ridge_params": 2049}
DEP_MODULES = ["mmau_evict", "probe_learnability", "importance_evict", "ibm_baselines", "evict_final",
               "perceiver_resampler", "mmar_evict", "config", "data_mmsu", "msweep_mcq", "mmau05_split"]
PERCEIVER_MD5 = "6449587a169fcfc98239915bc4820164"  # perceiver_resampler.py as shipped
PRINTED_SCHED_SHA1 = "3aa3175f69439ca005f91f594312d6d7e1e828cd"   # n_train 120, keeps .1/.25/.5, 4000


def md5f(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def sha1f(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()


def sha256f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def parse_glast(s):
    s = str(s).strip()
    if s in ("audio", "text"):
        return s
    return int(s)


def make_schedule(n, fracs, steps, seed=0):
    """(clip index, keep fraction) for every training step, in the order the original loop draws them:
    rt = random.Random(0); while step < steps: rt.shuffle(order); for i in order: rt.choice(fracs) ..."""
    rt = random.Random(seed)
    order = list(range(n))
    out = []
    while len(out) < steps:
        rt.shuffle(order)
        for i in order:
            out.append((i, rt.choice(fracs)))
            if len(out) >= steps:
                break
    return out


def state_sha1(sd):
    h = hashlib.sha1()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def binom_two_sided(k, n):
    import math
    if n == 0:
        return float("nan")
    k = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a, b, n_boot=10000, seed=0):
    a = np.asarray(a, float); b = np.asarray(b, float); d = a - b
    rng = np.random.default_rng(seed)
    bm = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    n10 = int(np.sum((a == 1) & (b == 0))); n01 = int(np.sum((a == 0) & (b == 1)))
    return {"diff": float(d.mean()), "ci95": [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))],
            "first_only_correct": n10, "second_only_correct": n01,
            "mcnemar_exact_p": binom_two_sided(n10, n10 + n01)}


def load_overlay_msweep(overlay_dir):
    """Pin the overlay's msweep_mcq (the copy with load_mmau05) before any release module can put
    lib/ first on sys.path and shadow it -- the same guard msweep_ablation_rb.py uses."""
    p = os.path.join(overlay_dir, "msweep_mcq.py")
    if not os.path.isfile(p):
        raise SystemExit("overlay msweep_mcq.py not found at %s (pass --overlay_dir)" % p)
    spec = importlib.util.spec_from_file_location("msweep_mcq", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["msweep_mcq"] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "load_mmau05"):
        raise SystemExit("%s has no load_mmau05: point --overlay_dir at experiments/overlay/" % p)
    return mod, p


def check_manifest05(tr, te, path):
    """The loaded split against the json-built manifest: key, role, gold letter, option count, question sha1."""
    want = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            want[int(r["sel_idx"])] = r
    got = SPL.manifest_rows(tr, te)
    bad = []
    if len(want) != len(got):
        bad.append(("count", len(got), len(want)))
    for r in got:
        w = want.get(r["sel_idx"])
        g = (r["role"], r["rb_key"], r["gold"], str(r["n_opts"]), r["q_sha1"])
        e = None if w is None else (w["role"], w["rb_key"], w["gold"], w["n_opts"], w["q_sha1"])
        if g != e:
            bad.append((r["sel_idx"], {"got": g, "manifest": e}))
    return bad


def load_perceiver_module():
    """The Perceiver module by explicit path: perceiver_resampler.py beside this script. Not on any import path,
    so pinned here by md5."""
    p = os.path.join(HERE, "perceiver_resampler.py")
    got = md5f(p)
    if got != PERCEIVER_MD5:
        raise SystemExit("perceiver_resampler.py md5 %s != %s (the shipped module)" % (got, PERCEIVER_MD5))
    spec = importlib.util.spec_from_file_location("perceiver_resampler", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["perceiver_resampler"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_data(a, msw, msw_path, MM, MRec):
    """MMAU-v05 speech items -> (train MRecs, test MRecs, split info). Exit 6 on any data mismatch."""
    items, _ = msw.load_mmau05(a.data_root, 10 ** 6, 0)
    tr, te, n_speech = SPL.speech_split(items, a.n_train, a.n_test, a.split_seed)
    del items
    s1 = SPL.split_sha1(tr, te)
    info = {"benchmark": "MMAU-v05.15.25 test-mini, task == speech", "n_speech": n_speech,
            "split_seed": a.split_seed, "split_sha1": s1, "unused": n_speech - len(tr) - len(te),
            "train_keys": [x["rb_key"] for x in tr], "test_keys": [x["rb_key"] for x in te],
            "test_subcat": [x.get("subcat") for x in te], "test_n_opts": [len(x["opts"]) for x in te],
            "overlay_msweep_mcq": {"path": msw_path, "md5": md5f(msw_path)},
            "manifest": {"path": a.manifest, "md5": md5f(a.manifest) if a.manifest else None}}
    print("mmau05: %d speech items; split seed %d -> train %d, test %d; split sha1 %s"
          % (n_speech, a.split_seed, len(tr), len(te), s1), flush=True)
    if a.expect_split_sha1 and s1 != a.expect_split_sha1:
        print("ERROR: split sha1 %s != expected %s" % (s1, a.expect_split_sha1), flush=True)
        sys.exit(6)
    if a.manifest:
        bad = check_manifest05(tr, te, a.manifest)
        info["manifest"].update({"checked": len(tr) + len(te), "mismatches": len(bad)})
        if bad:
            print("ERROR: %d split rows differ from the manifest, e.g. %s" % (len(bad), bad[:5]), flush=True)
            sys.exit(6)
        print("manifest check: %d rows match" % (len(tr) + len(te)), flush=True)

    def to_rec(x):
        opts = list(x["opts"])
        if len(opts) > len(MM.LETTERS):
            raise SystemExit("item %s has %d options > %d letters" % (x["rb_key"], len(opts), len(MM.LETTERS)))
        rec = MRec(np.asarray(x["wav"], np.float32), str(x["q"]), opts,
                   opts[SPL.LETTERS.index(x["gold"])], str(x.get("task")))
        if rec.answer_letter() != x["gold"]:
            raise SystemExit("item %s: MRec gold %r != loader gold %r" % (x["rb_key"], rec.answer_letter(), x["gold"]))
        return rec
    R_tr, R_te = [to_rec(x) for x in tr], [to_rec(x) for x in te]
    dur = np.array([len(r.audio) / 16000.0 for r in R_tr + R_te])
    info["seconds"] = {"min": float(dur.min()), "median": float(np.median(dur)), "max": float(dur.max())}
    print("clip seconds: min %.1f median %.1f max %.1f" % (dur.min(), np.median(dur), dur.max()), flush=True)
    return R_tr, R_te, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default=os.environ.get("AA_M3B", "Qwen/Qwen2.5-Omni-3B"))
    p.add_argument("--data_root", default=os.environ.get("AA_DATA_ROOT", "./audio_attn/data"),
                   help="holds mmau_v05/{mmau-test-mini.json,test_mini.parquet}")
    p.add_argument("--overlay_dir", default=os.path.normpath(os.path.join(HERE, "..", "overlay")))
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--init_seed", type=int, default=0, help="torch seed for the Perceiver's initialisation")
    p.add_argument("--manifest", default="", help="mmau05_speech_split.tsv; any mismatch -> exit 6")
    p.add_argument("--expect_split_sha1", default="", help="mmau05_split.split_sha1; mismatch -> exit 6")
    p.add_argument("--data_only", action="store_true", help="load and check the data, then exit (no GPU)")
    p.add_argument("--n_train", type=int, default=120)
    p.add_argument("--n_test", type=int, default=150)
    p.add_argument("--g_last", default="audio", help="target of the primary ridge: audio | text | <int k>")
    p.add_argument("--legacy_g_last", default="",
                   help="target of the optional last-k ridge (arm linear_select_last4); '' disables")
    p.add_argument("--prior_npy", default="", help="deployed universal prior (arm universal_select)")
    p.add_argument("--prior_sha1", default="cb521736b7cbadf8e89b9ac5c913d1eab56d4f19")
    p.add_argument("--expect_full_correct", type=int, default=-1, help="full-audio correct on test; else exit 7")
    p.add_argument("--fracs", default="0.10,0.25,0.50")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dz", type=int, default=512)
    p.add_argument("--nq", type=int, default=256)
    p.add_argument("--nlayer", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--ckpt_every", type=int, default=500)
    p.add_argument("--use_ckpt_ridge", action="store_true",
                   help="transfer: take the ridge from the checkpoint's source task "
                        "instead of refitting it on this benchmark")
    p.add_argument("--mem_frac", type=float, default=0.0, help="torch.cuda.set_per_process_memory_fraction")
    p.add_argument("--out", default=None)
    p.add_argument("--meta_out", default=None)
    a = p.parse_args()
    t_start = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    t0 = time.time()
    fracs = [float(x) for x in a.fracs.split(",")]
    glast = parse_glast(a.g_last)
    leg = parse_glast(a.legacy_g_last) if str(a.legacy_g_last).strip() else None

    # ---- data, checked against the json-built manifest before the model is loaded ------------------
    msw, msw_path = load_overlay_msweep(a.overlay_dir)   # pinned first: release modules reorder sys.path
    import mmau_evict as MM                                          # noqa: E402
    from mmar_evict import MRec                                      # noqa: E402
    R_tr, R_te, split_info = load_data(a, msw, msw_path, MM, MRec)
    D = os.path.join(a.data_root, "mmau_v05")
    data_meta = {"json": "mmau-test-mini.json",
                 "json_sha256": sha256f(os.path.join(D, "mmau-test-mini.json")),
                 "parquet": "test_mini.parquet",
                 "parquet_sha256": sha256f(os.path.join(D, "test_mini.parquet"))}
    if a.data_only:
        pm = md5f(os.path.join(HERE, "perceiver_resampler.py"))
        if pm != PERCEIVER_MD5:
            raise SystemExit("perceiver_resampler.py md5 %s != %s (the shipped module)" % (pm, PERCEIVER_MD5))
        if a.prior_npy and a.prior_sha1 and sha1f(a.prior_npy) != a.prior_sha1:
            raise SystemExit("prior sha1 %s != %s" % (sha1f(a.prior_npy), a.prior_sha1))
        print("data_only: OK; perceiver module md5 ok; %s" % json.dumps(
            {k: v for k, v in split_info.items() if not isinstance(v, list)}), flush=True)
        return

    import torch
    import torch.nn.functional as F
    from probe_learnability import build, ridge_fit, ridge_pred      # noqa: E402
    from importance_evict import clip_enc_g                          # noqa: E402
    from ibm_baselines import uniform_pool, sel_emb                  # noqa: E402
    from evict_final import splice_emb                               # noqa: E402
    PerceiverResampler = load_perceiver_module().PerceiverResampler

    dev = a.device
    if a.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
    events = []
    ev_path = (a.ckpt + ".events.jsonl") if a.ckpt else None
    if ev_path and os.path.exists(ev_path):
        events = [json.loads(x) for x in open(ev_path) if x.strip()]

    def log_event(**kw):
        kw = {"t": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "pid": os.getpid(), **kw}
        events.append(kw)
        if ev_path:
            with open(ev_path, "a") as f:
                f.write(json.dumps(kw) + "\n")
        print("[event]", json.dumps(kw), flush=True)

    recs = R_tr + R_te
    keys = split_info["train_keys"] + split_info["test_keys"]

    w_univ, prior_info = None, None
    if a.prior_npy:
        s1 = sha1f(a.prior_npy)
        if a.prior_sha1 and s1 != a.prior_sha1:
            print("ERROR: prior sha1 %s != %s" % (s1, a.prior_sha1), flush=True)
            sys.exit(6)
        w_univ = torch.tensor(np.load(a.prior_npy).astype(np.float32))
        prior_info = {"path": os.path.basename(a.prior_npy), "sha1": s1, "md5": md5f(a.prior_npy),
                      "shape": list(w_univ.shape)}

    from transformers import (Qwen2_5OmniProcessor,
                              Qwen2_5OmniThinkerForConditionalGeneration)
    import transformers
    proc = Qwen2_5OmniProcessor.from_pretrained(a.model_id)
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        a.model_id, dtype=torch.bfloat16, attn_implementation="eager")
    thinker.requires_grad_(False)
    thinker.to(dev).eval()
    audio_tok = thinker.config.audio_token_id
    cids = torch.tensor([proc.tokenizer.encode(x, add_special_tokens=False)[0]
                         for x in MM.LETTERS], device=dev)

    # ---- precheck: full-audio accuracy on the test items, before any training ----------------------
    pre = []
    with torch.no_grad():
        for j, rec in enumerate(recs[a.n_train:]):
            gt = rec.answer_letter()
            inputs = build(proc, rec, dev)
            _, _, _, _, full_last = clip_enc_g(thinker, inputs, audio_tok, glast)
            lg = full_last[cids].float().cpu().numpy()
            pf = int(lg.argmax())
            pre.append({"i": a.n_train + j, "key": keys[a.n_train + j], "gold": gt,
                        "full_pred": MM.LETTERS[pf], "full_ok": int(MM.LETTERS[pf] == gt),
                        "letter_logits": [round(float(x), 4) for x in lg]})
    n_full = sum(x["full_ok"] for x in pre)
    print("precheck: full-audio correct %d/%d (expected %s)" % (n_full, len(pre), a.expect_full_correct),
          flush=True)
    if a.out:
        json.dump({"full_correct": n_full, "n": len(pre), "expected": a.expect_full_correct, "items": pre},
                  open(a.out.replace(".json", "") + "_precheck.json", "w"), indent=1)
    if a.expect_full_correct >= 0 and n_full != a.expect_full_correct:
        print("ERROR: full-audio correct %d != expected %d -- stop and report" % (n_full, a.expect_full_correct),
              flush=True)
        sys.exit(7)

    # ---- train split: encoder states, span, and the frozen model's own answer distribution -------
    TR, Xtr, ytr, ytr_leg = [], [], [], []
    det = {"enc_maxabs": 0.0, "logit_maxabs": 0.0}
    for rec in recs[:a.n_train]:
        inputs = build(proc, rec, dev)
        enc, g, s, e, full_last = clip_enc_g(thinker, inputs, audio_tok, glast)
        Xtr.append(enc.float().cpu().numpy())
        ytr.append((g - g.mean()) / (g.std() + 1e-6))
        if leg is not None:
            enc2, g2, s2, e2, fl2 = clip_enc_g(thinker, inputs, audio_tok, leg)
            assert (s2, e2) == (s, e)
            det["enc_maxabs"] = max(det["enc_maxabs"], float((enc2.float() - enc.float()).abs().max()))
            det["logit_maxabs"] = max(det["logit_maxabs"], float((fl2.float() - full_last.float()).abs().max()))
            ytr_leg.append((g2 - g2.mean()) / (g2.std() + 1e-6))
            del enc2, fl2
        TR.append({"ids": inputs["input_ids"][0].cpu(), "s": s, "e": e,
                   "enc": enc.cpu(), "t": full_last.detach().float().cpu()})
        if len(TR) % 20 == 0:
            print("  precomputed %d" % len(TR), flush=True)
    if len(TR) != a.n_train:
        print("ERROR: %d training clips, expected %d" % (len(TR), a.n_train), flush=True)
        sys.exit(8)
    X = np.concatenate(Xtr)
    w = ridge_fit(X, np.concatenate(ytr))
    w_leg = ridge_fit(X, np.concatenate(ytr_leg)) if leg is not None else None
    del X, Xtr
    d = TR[0]["enc"].shape[-1]
    print("ridge fit on %d clips (%d tokens); d=%d; target %s; check target %s; two-forward determinism %s"
          % (len(TR), sum(len(y) for y in ytr), d, glast, leg, det), flush=True)

    torch.manual_seed(a.init_seed)            # seeded initialisation
    torch.cuda.manual_seed_all(a.init_seed)
    rng_state_sha1 = hashlib.sha1(torch.get_rng_state().numpy().tobytes()).hexdigest()
    R = PerceiverResampler(d, a.dz, a.nq, a.nlayer).to(dev).to(torch.bfloat16)
    init_sha1 = state_sha1(R.state_dict())
    n_par = sum(q.numel() for q in R.parameters())
    print("resampler %.2fM params (ridge %d); init seed %d, rng state sha1 %s, init sha1 %s"
          % (n_par / 1e6, d + 1, a.init_seed, rng_state_sha1, init_sha1), flush=True)
    opt = torch.optim.AdamW(R.parameters(), lr=a.lr)
    sched = make_schedule(len(TR), fracs, a.steps)
    sched_sha1 = hashlib.sha1(json.dumps(sched).encode()).hexdigest()
    print("schedule sha1 %s (expected %s: %s)" % (sched_sha1, PRINTED_SCHED_SHA1[:8],
          "identical" if sched_sha1 == PRINTED_SCHED_SHA1 else "DIFFERENT"), flush=True)
    step, losses, ridge_diff = 0, [], None
    if a.ckpt and os.path.exists(a.ckpt):
        st = torch.load(a.ckpt, map_location=dev)
        R.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]
        losses = list(st.get("losses", []))
        print("resumed at step %d" % step, flush=True)
        if a.use_ckpt_ridge:
            # Cross-task transfer: both arms from the source task (Tab. universal's held-out protocol).
            if "ridge_w" not in st:
                raise SystemExit("--use_ckpt_ridge: checkpoint has no ridge_w (retrain to save it)")
            w = st["ridge_w"].detach().float().cpu()
            w_leg = st["ridge_w_legacy"].detach().float().cpu() if st.get("ridge_w_legacy") is not None else None
            print("using the checkpoint's ridge (source task), not this benchmark's", flush=True)
            log_event(kind="transfer_load", step=step, ckpt_task=st.get("task"))
        else:
            if (st.get("sched_sha1") != sched_sha1 or st.get("n_train") != len(TR)
                    or st.get("split_sha1") != split_info["split_sha1"] or st.get("init_seed") != a.init_seed):
                print("ERROR: checkpoint schedule/split/seed %s/%s/%s/%s != this run's %s/%s/%s/%s"
                      % (st.get("sched_sha1"), st.get("n_train"), st.get("split_sha1"), st.get("init_seed"),
                         sched_sha1, len(TR), split_info["split_sha1"], a.init_seed), flush=True)
                sys.exit(9)
            # the ridges an uninterrupted run would use are the ones fitted at its start (in the checkpoint)
            ridge_diff = {"ridge_w": float((st["ridge_w"].float().cpu() - w).abs().max())}
            w = st["ridge_w"].detach().float().cpu()
            if w_leg is not None:
                ridge_diff["ridge_w_legacy"] = float((st["ridge_w_legacy"].float().cpu() - w_leg).abs().max())
                w_leg = st["ridge_w_legacy"].detach().float().cpu()
            log_event(kind="resume", step=step, init_sha1_this_process=init_sha1,
                      init_sha1_first=st.get("init_sha1"), ridge_maxabs_diff_vs_ckpt=ridge_diff)
    else:
        log_event(kind="fresh_start", init_sha1=init_sha1, rng_state_sha1=rng_state_sha1,
                  sched_sha1=sched_sha1, split_sha1=split_info["split_sha1"], init_seed=a.init_seed)

    emb = thinker.get_input_embeddings()
    R.train()
    win = []
    t_train = time.time()
    while step < a.steps:
        i, f = sched[step]
        c = TR[i]
        N = c["enc"].shape[0]
        k = max(1, int(N * f))
        ids = c["ids"].to(dev)
        v = emb(ids)
        comp = R(c["enc"].to(dev).to(torch.bfloat16), k).to(v.dtype)
        seq = torch.cat([v[:c["s"]], comp, v[c["e"]:]], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        s_log = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False,
                        return_dict=True).logits[0, -1]
        loss = F.kl_div(F.log_softmax(s_log.float(), -1),
                        F.softmax(c["t"].to(dev), -1), reduction="batchmean")
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(R.parameters(), 1.0)
        opt.step(); step += 1
        lv = loss.item()
        if not np.isfinite(lv):
            print("ERROR: non-finite loss at step %d" % step, flush=True)
            sys.exit(10)
        win.append(lv)
        if step % 200 == 0:
            losses.append([step, lv, float(np.mean(win))])
            print("  step %d/%d  KL %.4g  (mean of last %d: %.4g)  %.1fs"
                  % (step, a.steps, lv, len(win), np.mean(win), time.time() - t_train), flush=True)
            win = []
        if a.ckpt and step % a.ckpt_every == 0:
            tmp = a.ckpt + ".tmp"
            torch.save({"model": R.state_dict(), "opt": opt.state_dict(), "step": step,
                        "ridge_w": w, "ridge_w_legacy": w_leg, "sched_sha1": sched_sha1,
                        "n_train": len(TR), "fracs": fracs, "steps_target": a.steps, "task": "mmau05_speech",
                        "g_last": str(glast), "legacy_g_last": str(leg), "init_sha1": init_sha1,
                        "init_seed": a.init_seed, "split_sha1": split_info["split_sha1"],
                        "losses": losses}, tmp)
            os.replace(tmp, a.ckpt)
            log_event(kind="checkpoint", step=step)
    R.eval()
    final_sha1 = state_sha1(R.state_dict())

    # ---- eval: gold accuracy over the letter logits, as in the paper -------------------------------------
    arms = ["perceiver", "linear_select", "uniform_pool"]
    if w_leg is not None:
        arms.append("linear_select_last4")
    if w_univ is not None:
        arms.append("universal_select")
    acc = {m: {f: 0 for f in fracs} for m in arms}
    acc_full = total = 0
    items, pre_mismatch = [], []
    with torch.no_grad():
        for j, rec in enumerate(recs[a.n_train:]):
            gt = rec.answer_letter()
            if gt not in MM.LETTERS:
                continue
            gi = MM.LETTERS.index(gt)
            inputs = build(proc, rec, dev)
            enc, g, s, e, full_last = clip_enc_g(thinker, inputs, audio_tok, glast)
            N = e - s
            encf = enc.float().cpu().numpy()
            sc = {"linear_select": ridge_pred(w, encf)}
            if w_leg is not None:
                sc["linear_select_last4"] = ridge_pred(w_leg, encf)
            if w_univ is not None:
                sc["universal_select"] = ridge_pred(w_univ, encf)
            pf = int(full_last[cids].argmax().item())
            acc_full += int(pf == gi)
            total += 1
            it = {"i": a.n_train + j, "key": keys[a.n_train + j], "gold": gt, "N": N,
                  "n_opts": len(rec.choices), "full_pred": MM.LETTERS[pf], "full_ok": int(pf == gi),
                  "pred": {m: {} for m in arms}, "ok": {m: {} for m in arms}}
            if MM.LETTERS[pf] != pre[j]["full_pred"]:
                pre_mismatch.append(a.n_train + j)
            for f in fracs:
                k = max(1, int(N * f))
                embs = {"perceiver": R(enc.to(torch.bfloat16), k),
                        "linear_select": sel_emb(enc, np.argsort(sc["linear_select"])[-k:]),
                        "uniform_pool": uniform_pool(enc, k)}
                if w_leg is not None:
                    embs["linear_select_last4"] = sel_emb(enc, np.argsort(sc["linear_select_last4"])[-k:])
                if w_univ is not None:
                    embs["universal_select"] = sel_emb(enc, np.argsort(sc["universal_select"])[-k:])
                for m, em in embs.items():
                    last, _ = splice_emb(thinker, inputs, em, s, e, 1, dev)
                    pm = int(last[-1][cids].argmax().item())
                    acc[m][f] += int(pm == gi)
                    it["pred"][m][str(f)] = MM.LETTERS[pm]
                    it["ok"][m][str(f)] = int(pm == gi)
            items.append(it)
            if total % 25 == 0:
                print("  eval %d" % total, flush=True)

    print("\n==== MMAU-v05 speech gold accuracy, trained resampler vs frozen prior (n=%d, init seed %d) ===="
          % (total, a.init_seed))
    print("full audio: %.4f" % (acc_full / max(total, 1)))
    print("%-20s " % "arm" + "  ".join("keep %.2f" % f for f in fracs))
    res = {"n": total, "fracs": fracs, "full": acc_full / max(total, 1), "steps": a.steps,
           "n_train": len(TR), "resampler_params": n_par, "ridge_params": d + 1, "acc": {},
           "counts": {}, "full_correct": acc_full, "g_last": str(glast), "legacy_g_last": str(leg),
           "init_seed": a.init_seed, "split": split_info,
           "primary": "perceiver vs linear_select (ridge fitted in-script on the %d training clips, target %s)"
                      % (len(TR), glast),
           "prior": prior_info, "reference_mmau_mini": PRINTED}
    for m in arms:
        row = [acc[m][f] / max(total, 1) for f in fracs]
        res["acc"][m] = row
        res["counts"][m] = [acc[m][f] for f in fracs]
        print("%-20s " % m + "  ".join("    %.4f" % v for v in row))
    res["paired_vs_perceiver"] = {
        m: {str(f): paired([x["ok"]["perceiver"][str(f)] for x in items], [x["ok"][m][str(f)] for x in items])
            for f in fracs} for m in arms if m != "perceiver"}
    for m, v in res["paired_vs_perceiver"].items():
        print("perceiver - %-20s " % m + "  ".join(
            "%+.4f [%+.3f,%+.3f] p=%.3f" % (v[str(f)]["diff"], *v[str(f)]["ci95"], v[str(f)]["mcnemar_exact_p"])
            for f in fracs))
    res["precheck_full_mismatch_items"] = pre_mismatch
    res["loss_trace"] = losses
    res["peritem"] = items
    if total != a.n_test or any(len(x["pred"][m]) != len(fracs) for x in items for m in arms):
        print("ERROR: scored %d items, expected %d (or an arm is incomplete)" % (total, a.n_test), flush=True)
        if a.out:
            json.dump(res, open(a.out + ".INCOMPLETE", "w"), indent=1)
        sys.exit(8)
    # file names only (no absolute paths); the md5s identify the files
    meta = {"argv": sys.argv, "script": os.path.basename(__file__), "script_md5": md5f(os.path.abspath(__file__)),
            "modules": {m: {"file": os.path.basename(sys.modules[m].__file__), "md5": md5f(sys.modules[m].__file__)}
                        for m in DEP_MODULES if m in sys.modules and getattr(sys.modules[m], "__file__", None)},
            "model_id": a.model_id, "model_path": os.path.basename(os.path.realpath(a.model_id)) if os.path.isdir(a.model_id) else None,
            "model_commit": getattr(thinker.config, "_commit_hash", None),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "numpy": np.__version__, "python": sys.version.split()[0]},
            "data": dict(data_meta, loader="overlay msweep_mcq.load_mmau05 -> task == speech -> "
                                           "mmau05_split.speech_split(seed %d)" % a.split_seed,
                         n_speech=split_info["n_speech"], split_sha1=split_info["split_sha1"]),
            "prior": prior_info,
            "targets": {"linear_select": "clip_enc_g(..., %r): sum over layers, heads and rows of the audio->audio "
                                         "attention block, z-scored per clip; ridge_fit lam 10" % (glast,),
                        "linear_select_last4": "clip_enc_g(..., %r): last-%s-row attention" % (leg, leg)
                                               if leg is not None else None,
                        "universal_select": "deployed universal audio-row prior, not refitted"},
            "operating_points": {"keep_fracs": fracs, "k": "max(1, int(N * frac))"},
            "training": {"steps": a.steps, "lr": a.lr, "dz": a.dz, "nq": a.nq, "nlayer": a.nlayer,
                         "loss": "KL(student last-position logits || full-audio teacher), batch 1, AdamW, clip 1.0",
                         "schedule": "random.Random(0) as the original loop, generated up front",
                         "schedule_sha1": sched_sha1, "ckpt": a.ckpt, "ckpt_every": a.ckpt_every},
            "seeds": {"split": a.split_seed, "schedule": 0, "torch_init": a.init_seed,
                      "rng_state_sha1_before_init": rng_state_sha1,
                      "init_param_sha1": init_sha1, "final_param_sha1": final_sha1,
                      "bootstrap_seed": 0, "bootstrap_n": 10000},
            "two_forward_determinism": det, "ridge_diff_on_resume": ridge_diff, "events": events,
            "t_start_this_process": t_start, "t_end": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "elapsed_sec_this_process": time.time() - t0,
            "gpu": torch.cuda.get_device_name(0), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "mem_frac": a.mem_frac, "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 1e9}
    res["meta"] = meta
    if a.out:
        tmp = a.out + ".tmp"
        json.dump(res, open(tmp, "w"), indent=1)
        os.replace(tmp, a.out)
        print("saved " + a.out)
    if a.meta_out:
        json.dump(meta, open(a.meta_out, "w"), indent=1)
        print("saved " + a.meta_out)


if __name__ == "__main__":
    main()
