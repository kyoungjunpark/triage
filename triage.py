#!/usr/bin/env python3
"""One entry point for the complete-set experiments (Tab. 2 and App. H) and their calibration (App. F.1).

Every cell is one model, one benchmark and one budget. This script turns those parameters into the runner
commands that produced the paper's numbers, runs them, and merges and scores the outputs. Run it from the
repository root after `. core/env.sh`:

  python triage.py points [--model M] [--bench B] [--verify]   # the 48 operating points
  python triage.py run --model M --bench B [--budget conservative|aggressive|both] [--shard I] [--dry_run]
  python triage.py calibrate --model M --bench B [--dry_run]   # the calibration runs behind the points
  python triage.py rule                                        # the label-free rule on those runs
  python triage.py merge [--in DIR] [--out DIR]                # every complete cell, scored

Models: qwen2_5 (Qwen2.5-Omni-3B), qwen3 (Qwen3-Omni-30B-A3B-Instruct), voxtral (Voxtral-Mini-3B-2507),
phi4 (Phi-4-multimodal-instruct). Benchmarks: mmsu, dream, race, mmau05, mmar (multiple choice), ls_clean,
ls_other, fleurs (transcription) and tedlium (long-form transcription, all 11 talks in 60-s windows).

`run` without --shard runs every shard of the cell in turn; with --shard I it runs shard I only (or talk group I
on TEDLIUM), so shards can go to different GPUs. On a shared GPU, AA_MEMCAP=0.3 holds every job to that fraction
of the GPU's memory. --dry_run prints the commands instead of running them. Outputs go
to $RESULTS_DIR/{mcq,sp,asr,ted,gen}, where `merge` finds them. The shard counts are the ones we used. Every arm is
computed item by item, except that the multiple-choice random baseline draws from one seeded stream per process,
so it matches our numbers only with these shard counts.
"""
from __future__ import annotations
import argparse, glob, json, os, shlex, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DRY = False   # --dry_run: print commands, write nothing
OVERLAY = "experiments/overlay"
XARCH = "experiments/overlay_xarch"
TIERS = ("conservative", "aggressive")

MODELS = {   # env var holding the model id, released prior, its sha1, the short name in file names
    "qwen2_5": ("AA_M3B", "priors/qwen2_5_omni_3b.npy", "cb521736b7cbadf8e89b9ac5c913d1eab56d4f19", "3b"),
    "qwen3": ("AA_M30B", "priors/qwen3_omni_30b.npy", "9585f0e8d2722c90ac872fe6c95ef1945beb46f6", "30b"),
    "voxtral": ("AA_VOXTRAL", "priors/voxtral_mini_3b.npy", "3d827b3b95377e7066b36f66756d469300e40c1a", "voxtral"),
    "phi4": ("AA_PHI4", "priors/phi4_multimodal.npy", "33097da8a830b950f898e9803f7fcc4cd5f432f1", "phi4"),
}
XARCH_MODELS = ("voxtral", "phi4")   # their multiple-choice and transcription runners live in overlay_xarch/

# multiple choice: n_train passed to the runner, shards, scored items, whose operating points it uses
MCQ = {"mmsu": (400, 10, 5000, "mmsu"), "dream": (400, 8, 1913, "dream"), "race": (100, 8, 820, "race"),
       "mmau05": (0, 4, 1000, "mmsu"), "mmar": (0, 4, 997, "mmsu")}
SP_BENCH = ("mmsu", "dream", "race")   # SpeechPrune runs on these, 4 shards per budget
# transcription: runner --bench, shards, clips, whose operating points it uses
ASR = {"ls_clean": ("librispeech", 20, 2620, "ls_clean"), "ls_other": ("librispeech", 20, 2939, "ls_clean"),
       "fleurs": ("fleurs", 5, 647, "fleurs")}
TED_TALKS = ["0", "1", "2,3", "4", "5,6", "7", "8", "9", "10"]   # one command per talk group

MCQ_ARMS = ["random", "pool", "vad", "dart", "fastv", "headrouter", "s1_cov", "stage1", "stage12",
            "fastv_cont", "fastv_all_cont", "headrouter_cont", "speed"]
ASR_ARMS = ["s1_cov", "pool", "vad", "random", "dart", "fastvN_cont", "headrouter_cont", "fastvS_cont",
            "s12_cont", "speed"]
RESTART_AGGR = ["fastvN", "headrouter"]   # restarted mid-prefill baselines (Tab. G.2), aggressive budget only
SPDTRI = {   # cells of Tabs. D.5 and D.6 that also run speed-up-then-Triage
    ("qwen2_5", "dream", "aggressive"), ("qwen3", "race", "conservative"), ("voxtral", "race", "aggressive"),
    ("voxtral", "mmar", "conservative"), ("voxtral", "mmar", "aggressive"), ("voxtral", "ls_clean", "aggressive"),
    ("phi4", "ls_clean", "conservative"), ("phi4", "ls_other", "conservative"), ("phi4", "ls_other", "aggressive"),
    ("phi4", "tedlium", "conservative")}


def die(msg):
    sys.exit(f"[triage] {msg}")


def env_or_die(name):
    v = os.environ.get(name)
    if not v:
        die(f"{name} is not set (source core/env.sh first)")
    return v


def fmt(x):
    return f"{x:.2f}".rstrip("0").rstrip(".") if x < 1 else "1"


def points():
    return json.load(open(os.path.join(ROOT, "calibration", "operating_points.json")))


def point_key(bench):
    """The entry of operating_points.json a benchmark uses (MMAU-v05 and MMAR use MMSU's, test-other test-clean's)."""
    return MCQ[bench][3] if bench in MCQ else ASR[bench][3] if bench in ASR else "ted"


def point(model, bench, tier):
    r1, r2 = points()[model][point_key(bench)][tier][:2]
    return r1, r2


class Job:
    def __init__(self, what, argv, env=None, cwd=None, pythonpath=None):
        self.what, self.argv, self.env, self.cwd = what, argv, dict(env or {}), cwd or ROOT
        self.pythonpath = pythonpath

    def shell(self):
        env = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in self.env.items())
        pp = f"PYTHONPATH={shlex.quote(self.pythonpath)} " if self.pythonpath else ""
        cd = f"(cd {shlex.quote(os.path.relpath(self.cwd, ROOT))} && " if self.cwd != ROOT else ""
        cmd = f"{pp}{env + ' ' if env else ''}{' '.join(shlex.quote(a) for a in self.argv)}"
        return f"{cd}{cmd}{')' if cd else ''}"

    def run(self):
        e = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            e.setdefault(k, "8")   # one thread per core otherwise, which only slows a GPU job down
        e.update({k: str(v) for k, v in self.env.items()})
        if self.pythonpath:
            e["PYTHONPATH"] = self.pythonpath
        argv = self.argv
        cap = os.environ.get("AA_MEMCAP")   # e.g. 0.3: hold each job to that fraction of the GPU (shared GPUs)
        if cap and argv[0] == "python":
            argv = ["python", os.path.join(ROOT, "longaudio", "needle", "code", "memcap_run.py"), cap] + argv[1:]
        print(f"[triage] {self.what}\n  {self.shell()}{'  (memory cap ' + cap + ')' if cap else ''}", flush=True)
        r = subprocess.run(argv, env=e, cwd=self.cwd)
        if r.returncode:
            die(f"{self.what}: exit {r.returncode}")


def pythonpath(folder):
    code = os.environ.get("AA_CODE", "")
    if folder == XARCH:
        parts = [os.path.join(ROOT, XARCH), os.path.join(ROOT, "experiments", "xarch_base"), os.path.join(ROOT, "lib")]
    else:
        parts = [os.path.join(ROOT, folder)] + ([code] if code else [])
    return ":".join(parts)


def xarch_prior(model):
    """The Voxtral and Phi-4 multiple-choice runner reads a prior only under the name universal_prior_<arch>_*."""
    src = os.path.join(ROOT, MODELS[model][1])
    d = os.path.join(env_or_die("RESULTS_DIR"), "priors_x")
    dst = os.path.join(d, f"universal_prior_{model}_audio.npy")
    if os.path.exists(dst):
        if open(dst, "rb").read() != open(src, "rb").read():
            die(f"{dst} differs from {src}; remove it")
    elif not DRY:
        os.makedirs(d, exist_ok=True)
        shutil.copyfile(src, dst)
    return dst


# --------------------------------------------------------------------------------------------- run
def mcq_jobs(model, bench, tier, shard):
    n_train, k, _, _ = MCQ[bench]
    r1, r2 = point(model, bench, tier)
    x = model in XARCH_MODELS
    folder = XARCH if x else OVERLAY
    res = os.path.join(env_or_die("RESULTS_DIR"), "mcq")
    arms = MCQ_ARMS + (["headrouter_uni_cont"] if model == "qwen2_5" else []) \
        + (["speed_tri"] if (model, bench, tier) in SPDTRI else [])
    prior = xarch_prior(model) if x else MODELS[model][1]
    t = tier[:4]
    jobs = []
    for i in ([shard] if shard is not None else range(k)):
        env = {"AA_FULLSET": 1, "AA_RB_SHARD": f"{i}/{k}", "AA_SKIP_LOCAL_FIT": 1, "RESULTS_DIR": res}
        if model == "voxtral":
            env["AA_RB_REALTOK"] = 1
        argv = ["python", f"{folder}/msweep_ablation_rb.py", "--bench", bench, "--model_id", env_or_die(MODELS[model][0]),
                "--arch", model, "--data_root", env_or_die("AA_DATA_ROOT"), "--n_train", str(n_train), "--n_test", "400",
                "--L", "2", "--prior_npy", prior, "--ops", f"{tier}:{fmt(r1)},{fmt(r2)}"]
        if x:
            argv += ["--prior_target", "audio", "--obs_rows", "text", "--max_sec", "240"]
        argv += ["--only", "full," + ",".join(arms), "--out_tag", f"_{t}_s{i}of{k}"]
        jobs.append(Job(f"{model} {bench} {tier} shard {i}/{k}", argv, env, pythonpath=pythonpath(folder)))
    if bench in SP_BENCH:
        sp = os.path.join(env_or_die("RESULTS_DIR"), "sp")
        for i in ([shard] if shard is not None and shard < 4 else [] if shard is not None else range(4)):
            env = {"AA_FULLSET": 1, "AA_RB_SHARD": f"{i}/4"}
            if model == "voxtral":
                env["AA_RB_REALTOK"] = 1
            argv = ["python", f"{folder}/mcq_speechprune_rb.py", "--bench", bench, "--model_id",
                    env_or_die(MODELS[model][0]), "--arch", model, "--data_root", env_or_die("AA_DATA_ROOT"),
                    "--prior_npy", MODELS[model][1], "--prior_sha1", MODELS[model][2], "--ops",
                    f"{tier}:{fmt(r1)},{fmt(r2)}", "--arms", "full,stage1,sp", "--n_train", "100", "--n_test", "400"]
            if x:
                argv += ["--max_sec", "240"]
            argv += ["--out", os.path.join(sp, f"sp_{model}_{bench}_{t}_s{i}of4.json")]
            jobs.append(Job(f"{model} {bench} {tier} SpeechPrune shard {i}/4", argv, env, pythonpath=pythonpath(folder)))
    return jobs


def asr_arms(model, bench, tier):
    return ASR_ARMS + (RESTART_AGGR if tier == "aggressive" else []) \
        + (["speed_tri"] if (model, bench, tier) in SPDTRI else [])


def asr_jobs(model, bench, tier, shard):
    runner_bench, k, _, _ = ASR[bench]
    r1, r2 = point(model, bench, tier)
    x = model in XARCH_MODELS
    folder = XARCH if x else OVERLAY
    out = os.path.join(env_or_die("RESULTS_DIR"), "asr")
    env = {"AA_RB_SKIP_MK": 1}
    if tier == "aggressive":
        env["AA_RB_SKIP_FULL"] = 1   # full audio is decoded once, in the conservative pass
    if model == "voxtral":
        env["AA_RB_REALTOK"] = 1
    if bench == "ls_clean":
        env["AA_LS"] = env_or_die("AA_LS")
    elif bench == "ls_other":
        env["AA_LS"] = os.environ.get("AA_LS_OTHER") or os.path.join(env_or_die("AA_DATA_ROOT"), "benchmarks",
                                                                      "librispeech", "other", "test")
    jobs = []
    for i in ([shard] if shard is not None else range(k)):
        argv = ["python", f"{folder}/asr_full_matrix_rb.py", "--bench", runner_bench, "--arch", model,
                "--tag", f"{bench}_{MODELS[model][3]}_{tier[:4]}", "--all_clips", "--shard", f"{i}/{k}",
                "--min_tok", "2", "--prior_npy", MODELS[model][1], "--asr_prompt", "harness" if x else "cookbook",
                "--deploy_max_new_tokens", "256", "--selection_context", "prompt_only_selfdistill",
                "--r1", fmt(r1), "--keeps", fmt(r2), "--s1_rule", "cov", "--only", ",".join(asr_arms(model, bench, tier)),
                "--outdir", out]
        jobs.append(Job(f"{model} {bench} {tier} shard {i}/{k}", argv, env, pythonpath=pythonpath(folder)))
    return jobs


def ted_jobs(model, tier, shard):
    env_or_die("AA_TEDLIUM")
    r1, r2 = point(model, "tedlium", tier)
    out = os.path.join(env_or_die("RESULTS_DIR"), "ted")
    arms = ",".join(asr_arms(model, "tedlium", tier))
    t = tier[:4]
    common = ["--all_windows", "--keeps", fmt(r2), "--r1", fmt(r1), "--s1_rule", "cov", "--obs_rows", "all"]
    jobs = []
    for gi in ([shard] if shard is not None else range(len(TED_TALKS))):
        T = TED_TALKS[gi]
        tt = T.replace(",", "")
        env = {}
        if model in ("qwen2_5", "qwen3"):
            env["AA_RB_TAG"] = f"_{t}"
            argv = ["python", f"{OVERLAY}/asr_longform_rb.py", "--model", MODELS[model][3], "--talks", T,
                    "--asr_prompt", "cookbook", "--prior_npy", MODELS[model][1], "--methods", arms,
                    "--deploy_max_new_tokens", "512", "--outdir", out] + common
        elif model == "voxtral":
            env["AA_RB_REALTOK"] = 1
            argv = ["python", f"{OVERLAY}/voxtral_ted_rb.py", "--bench", "tedlium", "--talks", T, "--use_prior",
                    MODELS[model][1], "--only", arms, "--max_new_tokens", "512", "--fastv_rows", "trailing",
                    "--out", os.path.join(out, f"voxtral_ted_t{tt}_{t}.json")] + common
        else:
            argv = ["python", f"{OVERLAY}/phi4_ted_rb.py", "--bench", "tedlium", "--talks", T, "--use_prior",
                    MODELS[model][1], "--methods", arms, "--max_new_tokens", "512", "--fastv_rows", "trailing",
                    "--tag", f"_ted_t{tt}_{t}", "--outdir", out] + common
        jobs.append(Job(f"{model} tedlium {tier} talks {T}", argv, env, pythonpath=pythonpath(OVERLAY)))
    return jobs


def gen_jobs(model, bench, shard):
    """Full-audio free-text answers on MMAU-v05 and MMAR for the official evaluators (Tab. H.7; Qwen models)."""
    out = os.path.join(env_or_die("RESULTS_DIR"), "gen")
    jobs = []
    for i in ([shard] if shard is not None and shard < 4 else [] if shard is not None else range(4)):
        argv = ["python", f"{OVERLAY}/mcq_generate_rb.py", "--bench", bench, "--model_id", env_or_die(MODELS[model][0]),
                "--arch", model, "--data_root", env_or_die("AA_DATA_ROOT"),
                "--out", os.path.join(out, f"gen_{model}_{bench}_s{i}of4.json")]
        jobs.append(Job(f"{model} {bench} free-text answers shard {i}/4", argv, {"AA_RB_SHARD": f"{i}/4"},
                        pythonpath=pythonpath(OVERLAY)))
    return jobs


def cmd_run(a):
    k = MCQ[a.bench][1] if a.bench in MCQ else ASR[a.bench][1] if a.bench in ASR else len(TED_TALKS)
    if a.shard is not None and not 0 <= a.shard < k:
        die(f"--shard runs from 0 to {k - 1} on {a.bench}" + (" (one talk group each)" if a.bench == "tedlium" else ""))
    tiers = TIERS if a.budget == "both" else (a.budget,)
    jobs = []
    for tier in tiers:   # conservative first: its transcription pass decodes full audio
        if a.bench in MCQ:
            jobs += mcq_jobs(a.model, a.bench, tier, a.shard)
        elif a.bench in ASR:
            jobs += asr_jobs(a.model, a.bench, tier, a.shard)
        else:
            jobs += ted_jobs(a.model, tier, a.shard)
    if a.bench in ("mmau05", "mmar") and a.model in ("qwen2_5", "qwen3"):
        jobs += gen_jobs(a.model, a.bench, a.shard)
    for j in jobs:
        if a.dry_run:
            print(j.shell())
        else:
            for d in ("mcq", "sp", "asr", "ted", "gen"):
                os.makedirs(os.path.join(env_or_die("RESULTS_DIR"), d), exist_ok=True)
            j.run()


# --------------------------------------------------------------------------------------- calibrate
MCQ_R1 = [0.35, 0.5, 0.65, 0.85, 1.0]                                  # the grids of calibration/label_free_rule.py
MCQ_R2 = [0.1, 0.2, 0.25, 0.35, 0.45, 0.55, 0.65]
ASR_R1 = [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
ASR_R2 = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.5, 0.4, 0.3, 0.2, 0.1]
TED_R1 = [0.95, 0.85, 0.75, 0.65, 0.5, 0.35, 0.2]
TED_R2 = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
QWEN_ASR_GRID = {   # the Qwen transcription grids (per-benchmark prior, App. F.1): tag, clips per split, n_train
    ("qwen2_5", "ls_clean"): ("F_ls3", 50, 40), ("qwen2_5", "fleurs"): ("F_fl3", 50, 40),
    ("qwen3", "ls_clean"): ("F_ls30", 25, 40), ("qwen3", "fleurs"): ("F_fl30", 25, 40)}


def calib_jobs(model, bench):
    root = os.path.join(env_or_die("RESULTS_DIR"), "calib")
    ids = os.path.join(ROOT, "calibration", "ids")
    x = model in XARCH_MODELS
    rt = {"AA_RB_REALTOK": 1} if model == "voxtral" else {}
    jobs = []
    if bench in ("mmsu", "dream", "race"):
        folder = XARCH if x else OVERLAY
        grid = ";".join(f"g{int(round(r1 * 100)):03d}_{int(round(r2 * 100)):02d}:{r1:g},{r2:g}"
                        for r1 in MCQ_R1 for r2 in MCQ_R2 if r2 < r1)
        prior = xarch_prior(model) if x else MODELS[model][1]
        for split in ("cal", "test"):
            env = {"AA_FULLSET": 1, "AA_RB_IDS": os.path.join(ids, f"mcq_{bench}_{split}.json"), "AA_RB_FULLCACHE": 1,
                   "AA_SKIP_LOCAL_FIT": 1, "RESULTS_DIR": os.path.join(root, "mcq"), **rt}
            argv = ["python", f"{folder}/msweep_ablation_rb.py", "--bench", bench, "--model_id",
                    env_or_die(MODELS[model][0]), "--arch", model, "--data_root", env_or_die("AA_DATA_ROOT"),
                    "--n_train", str(MCQ[bench][0]), "--n_test", "400", "--L", "2", "--prior_npy", prior, "--ops", grid]
            if x:
                argv += ["--prior_target", "audio", "--obs_rows", "text", "--max_sec", "240"]
            argv += ["--only", "full,stage12", "--out_tag", f"_calib_{split}"]
            jobs.append(Job(f"calibrate {model} {bench} {split}", argv, env, pythonpath=pythonpath(folder)))
    elif (model, bench) in QWEN_ASR_GRID:
        tag, n, n_train = QWEN_ASR_GRID[(model, bench)]
        env = {"AA_LS": env_or_die("AA_LS")} if bench == "ls_clean" else {}
        argv = ["python", "core/calibrate_asr.py", "--arch", model, "--bench", ASR[bench][0], "--tag", tag,
                "--n_train", str(n_train), "--n_cal", str(n), "--n_test", str(n), "--prior_target", "audio",
                "--obs_rows", "all", "--outdir", root]
        jobs.append(Job(f"calibrate {model} {bench} (grid with a per-benchmark prior)", argv, env))
    elif bench in ("ls_clean", "fleurs") and x:
        for r1 in ASR_R1:
            env = {"AA_RB_IDS": os.path.join(ids, f"asr_{bench}_all.json"), "AA_RB_SKIP_MK": 1, **rt}
            if bench == "ls_clean":
                env["AA_LS"] = env_or_die("AA_LS")
            if r1 != ASR_R1[0]:
                env["AA_RB_SKIP_FULL"] = 1   # the first run decodes full audio
            argv = ["python", f"{XARCH}/asr_full_matrix_rb.py", "--bench", ASR[bench][0], "--arch", model,
                    "--tag", f"calib_{bench}_{model}_r{r1:g}", "--all_clips", "--min_tok", "2", "--prior_npy",
                    MODELS[model][1], "--asr_prompt", "harness", "--deploy_max_new_tokens", "256",
                    "--selection_context", "prompt_only_selfdistill", "--r1", f"{r1:g}",
                    "--keeps", ",".join(f"{r2:g}" for r2 in ASR_R2 if r2 < r1), "--s1_rule", "cov",
                    "--only", "s12_cont", "--outdir", os.path.join(root, "asr")]
            jobs.append(Job(f"calibrate {model} {bench} r1={r1:g}", argv, env, pythonpath=pythonpath(XARCH)))
    elif bench == "tedlium" and x:
        env_or_die("AA_TEDLIUM")
        for r1 in TED_R1:
            env = {"AA_RB_WINS": os.path.join(ids, "ted_all.json"), **rt}
            keeps = ",".join(f"{r2:g}" for r2 in TED_R2 if r2 < r1)
            common = ["--bench", "tedlium", "--all_windows", "--use_prior", MODELS[model][1], "--keeps", keeps,
                      "--r1", f"{r1:g}", "--s1_rule", "cov", "--max_new_tokens", "512", "--obs_rows", "all",
                      "--fastv_rows", "trailing"]
            if model == "voxtral":
                argv = ["python", f"{OVERLAY}/voxtral_ted_rb.py"] + common + [
                    "--only", "s12_cont", "--out", os.path.join(root, "ted", f"voxtral_ted_calib_r{r1:g}.json")]
            else:
                argv = ["python", f"{OVERLAY}/phi4_ted_rb.py"] + common + [
                    "--methods", "s12_cont", "--tag", f"_ted_calib_r{r1:g}", "--outdir", os.path.join(root, "ted")]
            jobs.append(Job(f"calibrate {model} tedlium r1={r1:g}", argv, env, pythonpath=pythonpath(OVERLAY)))
    elif bench == "tedlium":
        die("the Qwen TEDLIUM grids (asr_calib_wer.py on 60-s TEDLIUM windows, with a per-benchmark prior) are in "
            "calibration/grids_qwen_asr/; `python triage.py points --verify` derives the points from them")
    else:
        die(f"{bench} has no calibration of its own: it uses the points of "
            f"{MCQ[bench][3] if bench in MCQ else ASR[bench][3]}")
    return jobs


def cmd_calibrate(a):
    if not a.dry_run:
        for d in ("mcq", "asr", "ted"):
            os.makedirs(os.path.join(env_or_die("RESULTS_DIR"), "calib", d), exist_ok=True)
    for j in calib_jobs(a.model, a.bench):
        print(j.shell()) if a.dry_run else j.run()
    if (a.model, a.bench) in QWEN_ASR_GRID and not a.dry_run:
        tag = QWEN_ASR_GRID[(a.model, a.bench)][0]
        Job("the two points", ["python", "calibration/pick_ops_asr.py",
                               os.path.join(env_or_die("RESULTS_DIR"), "calib", f"asr_calib_wer_{tag}.json")]).run()


def cmd_rule(a):
    root = os.path.join(env_or_die("RESULTS_DIR"), "calib")
    Job("the label-free rule", ["python", os.path.join(ROOT, "calibration", "label_free_rule.py"), "--root", root,
                                "--ids", os.path.join(ROOT, "calibration", "ids")],
        cwd=os.path.join(ROOT, OVERLAY), pythonpath=pythonpath(OVERLAY)).run()


# ------------------------------------------------------------------------------------------ points
def cmd_points(a):
    P = points()
    if a.bench in ("mmau05", "mmar", "ls_other"):
        print(f"{a.bench} uses the points of {point_key(a.bench)}")
    for m in MODELS:
        if a.model and m != a.model:
            continue
        for b, tiers in P[m].items():
            if a.bench and b != point_key(a.bench):
                continue
            row = "  ".join(f"{t}: r1 {v[0]:g}, r2 {v[1]:g} (drop {v[2]:.3f}{', ' + ', '.join(v[3]) if v[3] else ''})"
                            for t, v in tiers.items())
            print(f"{m:8s} {'tedlium' if b == 'ted' else b:9s} {row}")
    if a.verify:   # the Qwen transcription points from their grids (CPU, seconds)
        bad = 0
        for f in sorted(glob.glob(os.path.join(ROOT, "calibration", "grids_qwen_asr", "*.json"))):
            m, b = os.path.basename(f)[:-5].rsplit("_", 1) if not f.endswith("_ls_clean.json") else \
                (os.path.basename(f)[:-len("_ls_clean.json")], "ls_clean")
            r = subprocess.run([sys.executable, os.path.join(ROOT, "calibration", "pick_ops_asr.py"), f],
                               capture_output=True, text=True)
            got = {ln.split()[1]: (float(ln.split()[2]), float(ln.split()[3])) for ln in r.stdout.splitlines()
                   if len(ln.split()) >= 4}
            for t in TIERS:
                want = tuple(P[m][b][t][:2])
                ok = got.get(t) == want
                bad += not ok
                print(f"verify {m:8s} {b:9s} {t:12s} grid {got.get(t)}  printed {want}  {'ok' if ok else 'DIFFERS'}")
        print("all twelve Qwen transcription points agree" if not bad else f"{bad} point(s) differ")


# ------------------------------------------------------------------------------------------- merge
def complete(pattern, k):
    """The files of a sharded run, or None unless shards 0..k-1 are all there."""
    fs = sorted(glob.glob(pattern))
    return fs if len(fs) == k else None


def cmd_merge(a):
    IN = a.inp or env_or_die("RESULTS_DIR")
    OUT = a.out or os.path.join(IN, "merged")
    os.makedirs(OUT, exist_ok=True)
    ms = os.path.join(ROOT, "experiments", "analysis", "merge_score.py")

    def score(name, args):
        log = os.path.join(OUT, name + ".log")
        with open(log, "w") as fh:
            r = subprocess.run([sys.executable, ms] + args + ["--out", os.path.join(OUT, name + ".json")],
                               stdout=fh, stderr=subprocess.STDOUT)
        print(f"[{'ok' if r.returncode == 0 else 'FAIL'}] {name}{'' if r.returncode == 0 else ' (see ' + log + ')'}")

    for m in MODELS:
        for b, (_, k, n, _) in MCQ.items():
            runs = [f"{IN}/mcq/ablnamed_{m}_{b}_{t[:4]}_s*of{k}.json" for t in TIERS]
            if not all(complete(p, k) for p in runs):
                print(f"[skip] mcq_{b}_{m}: both budgets need {k} shards each")
                continue
            args = ["mcq", "--runs", ",".join(runs), "--expect", str(n)]
            if b in SP_BENCH:
                sp = f"{IN}/sp/sp_{m}_{b}_*_s*of4.json"
                if len(glob.glob(sp)) == 8:
                    args += ["--sp", sp]
                else:
                    print(f"[note] mcq_{b}_{m}: merged without SpeechPrune (needs 4 shards per budget)")
            score(f"mcq_{b}_{m}", args)
        s = MODELS[m][3]
        for b, (_, k, n, _) in ASR.items():
            runs = [f"{IN}/asr/asr_full_matrix_{b}_{s}_{t[:4]}_s*of{k}.json" for t in TIERS]
            if not all(complete(p, k) for p in runs):
                print(f"[skip] asr_{b}_{s}: both budgets need {k} shards each")
                continue
            score(f"asr_{b}_{s}", ["asr", "--runs", ",".join(runs), "--expect", str(n)])
        pat = {"qwen2_5": "asr_longform_tedlium_3b_*_t*_{t}.json", "qwen3": "asr_longform_tedlium_30b_*_t*_{t}.json",
               "voxtral": "voxtral_ted_t*_{t}.json", "phi4": "phi4_asr_transfer_ted_t*_{t}.json"}[m]
        runs = [f"{IN}/ted/" + pat.format(t=t[:4]) for t in TIERS]
        if not all(complete(p, len(TED_TALKS)) for p in runs):
            print(f"[skip] ted_{s}: both budgets need {len(TED_TALKS)} talk groups each")
        elif not os.environ.get("AA_TED_GOLD"):
            print(f"[skip] ted_{s}: set AA_TED_GOLD (README, Merging and scoring)")
        else:
            score(f"ted_{s}", ["ted", "--runs", ",".join(runs), "--gold", os.environ["AA_TED_GOLD"]])
        for b, ev in (("mmau05", "mmau"), ("mmar", "mmar_eval")):   # free-text answers, official evaluators
            if m not in ("qwen2_5", "qwen3"):
                continue
            fs = complete(f"{IN}/gen/gen_{m}_{b}_s*of4.json", 4)
            if not fs:
                continue
            rows = [r for f in fs for r in json.load(open(f))]
            if len({r["rb_key"] for r in rows}) != len(rows):
                print(f"[FAIL] gen_{m}_{b}: repeated rb_key")
                continue
            # gen_cascade.py reads the shards, the cascade output and the merged multiple-choice file from one folder
            for f in fs + glob.glob(f"{IN}/gen/cascade_{m}_{b}.json"):
                shutil.copyfile(f, os.path.join(OUT, os.path.basename(f)))
            path = os.path.join(OUT, f"gen_{m}_{b}_all.json")
            json.dump(rows, open(path, "w"))
            evaluator = os.path.join(ROOT, "experiments", ev, "evaluation.py")
            if not os.path.exists(evaluator):
                print(f"[note] gen_{m}_{b}: {len(rows)} answers; put the official evaluator at {evaluator}")
                continue
            with open(os.path.join(OUT, f"gen_{m}_{b}.log"), "w") as fh:
                r = subprocess.run([sys.executable, evaluator, "--input", path], stdout=fh, stderr=subprocess.STDOUT)
            print(f"[{'ok' if r.returncode == 0 else 'FAIL'}] gen_{m}_{b} (official evaluator, see gen_{m}_{b}.log)")


# -------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    benches = list(MCQ) + list(ASR) + ["tedlium"]
    s = sub.add_parser("points", help="print the operating points")
    s.add_argument("--model", choices=list(MODELS)); s.add_argument("--bench", choices=benches)
    s.add_argument("--verify", action="store_true", help="re-derive the Qwen transcription points from their grids")
    s = sub.add_parser("run", help="run one cell (model x benchmark), both budgets by default")
    s.add_argument("--model", required=True, choices=list(MODELS)); s.add_argument("--bench", required=True, choices=benches)
    s.add_argument("--budget", default="both", choices=["both", *TIERS])
    s.add_argument("--shard", type=int, help="run only this shard (TEDLIUM: this talk group)")
    s.add_argument("--dry_run", action="store_true")
    s = sub.add_parser("calibrate", help="the calibration runs of one model and benchmark")
    s.add_argument("--model", required=True, choices=list(MODELS))
    s.add_argument("--bench", required=True, choices=["mmsu", "dream", "race", "ls_clean", "fleurs", "tedlium"])
    s.add_argument("--dry_run", action="store_true")
    sub.add_parser("rule", help="apply the label-free rule to the calibration runs")
    s = sub.add_parser("merge", help="merge and score every complete cell")
    s.add_argument("--in", dest="inp", default=""); s.add_argument("--out", default="")
    a = p.parse_args()
    global DRY
    DRY = bool(getattr(a, "dry_run", False))
    {"points": cmd_points, "run": cmd_run, "calibrate": cmd_calibrate, "rule": cmd_rule, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
