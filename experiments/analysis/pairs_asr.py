"""pairs_asr.py <merged_name> [...] : paired bootstrap (5,000 clips) of both candidates for transcription
"ours" (s12_cont, two-stage continued; s1_cov, bin coverage) against every other arm at the same keep and
against full audio, on merged ASR files (results/merged/<merged_name>.json from merge_score.py asr), or on
merged TEDLIUM files (merge_score.py ted), where the bootstrap resamples talks instead of clips.
Lower WER is better; "ours better" means the interval of ours - baseline lies below 0."""
import json, numpy as np, os, sys
R = os.environ.get("AA_MERGED", "./results/merged")
B = 5000
BASE = ("headrouter_cont", "fastvN_cont", "fastvS_cont", "speed", "dart", "headrouter", "fastvN", "pool", "vad",
        "random", "s1_cov", "s12_cont")
def tag(lo, hi):
    return "ours better" if hi < 0 else ("OURS WORSE" if lo > 0 else "tie")
for name in sys.argv[1:]:
    rng = np.random.default_rng(0)
    d = json.load(open(f"{R}/{name}.json")); pc = d.get("per_clip") or d["per_talk"]; keys = sorted(pc)
    w = np.array([pc[k]["w"] for k in keys], float)
    E = {a: np.array([pc[k][a] for k in keys], float) for a in pc[keys[0]] if a != "w"}
    idx = rng.integers(0, len(keys), (B, len(keys))); ww = w[idx].sum(1)
    keeps = sorted({a.rsplit("_", 1)[1] for a in E if a.startswith(("s12_cont_", "s1_cov_"))}, reverse=True)
    print(f"{name}: n={len(keys)} words={int(w.sum())} full {E['full'].sum() / w.sum():.4f}")
    for kp in keeps:
        for ours in (f"s12_cont_{kp}", f"s1_cov_{kp}"):
            if ours not in E: continue
            eo = E[ours]
            print(f"  keep {kp} {ours:14s} {eo.sum() / w.sum():.4f}")
            for x in ("full",) + BASE:
                arm = x if x == "full" else f"{x}_{kp}"
                if arm == ours or arm not in E: continue
                ev = E[arm]
                m = (eo[idx].sum(1) - ev[idx].sum(1)) / ww
                lo, hi = np.percentile(m, 2.5), np.percentile(m, 97.5)
                print(f"    - {arm:22s} {ev.sum() / w.sum():.4f}  diff {(eo.sum() - ev.sum()) / w.sum():+.4f} "
                      f"[{lo:+.4f},{hi:+.4f}]  {tag(lo, hi)}")
