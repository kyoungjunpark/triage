"""tally.py <merged_dir> : where ours stands against every baseline over the merged complete-set cells.
Ours is stage12 on multiple choice and s12_cont (two-stage cut, continued) on transcription. For each cell and
budget: ours, full audio, and every external baseline at the same budget, with a paired bootstrap (5,000) of
ours' advantage (accuracy gained, or WER removed), so > 0 always means ours is better. Then, per task and
budget: wins/ties/losses against the best baseline and against DART, ours' largest deficit, and how far each
baseline trails ours somewhere (the "no safe substitute" test). Core = the Table 2 benchmarks.
AA_TALLY_ASR_OURS=s1_cov tallies bin coverage as the transcription candidate instead. Reads the files that
`triage.py merge` writes, one per cell."""
import json, numpy as np, os, sys
D = sys.argv[1]; B = 5000
MCQ_BASE = ("fastv_cont", "fastv_all_cont", "headrouter_cont", "headrouter_uni_cont", "dart", "speed", "pool", "vad",
            "random", "speechprune", "fastv", "fastv_all", "headrouter")
ASR_BASE = ("fastvN_cont", "headrouter_cont", "dart", "speed", "pool", "vad", "random", "fastvN", "headrouter")
EXCL = set(filter(None, os.environ.get("AA_TALLY_EXCLUDE", "").split(",")))   # e.g. "speed": the tally without it
MCQ_BASE = tuple(x for x in MCQ_BASE if x not in EXCL); ASR_BASE = tuple(x for x in ASR_BASE if x not in EXCL)
RESTART = {"fastv", "fastv_all", "headrouter", "fastvN"}
OURS = os.environ.get("AA_TALLY_ASR_OURS", "s12_cont")   # transcription candidate
CORE = {"MMSU", "DREAM", "RACE", "test-clean", "FLEURS", "TEDLIUM"}
CELLS = [("mcq", "3B", "MMSU", "mcq_mmsu_qwen2_5"), ("mcq", "3B", "DREAM", "mcq_dream_qwen2_5"),
         ("mcq", "3B", "RACE", "mcq_race_qwen2_5"), ("mcq", "3B", "MMAU", "mcq_mmau05_qwen2_5"),
         ("mcq", "3B", "MMAR", "mcq_mmar_qwen2_5"), ("mcq", "30B", "DREAM", "mcq_dream_qwen3"),
         ("mcq", "30B", "RACE", "mcq_race_qwen3"), ("mcq", "30B", "MMSU", "mcq_mmsu_qwen3"),
         ("mcq", "30B", "MMAU", "mcq_mmau05_qwen3"), ("mcq", "30B", "MMAR", "mcq_mmar_qwen3")] + \
        [("mcq", m, b.upper().replace("MMAU05", "MMAU"), f"mcq_{b}_{a}") for m, a in (("Voxtral", "voxtral"), ("Phi-4", "phi4"))
         for b in ("mmsu", "dream", "race", "mmau05", "mmar")] + \
        [("asr", "3B", "test-clean", "asr_ls_clean_3b"), ("asr", "3B", "test-other", "asr_ls_other_3b"),
         ("asr", "3B", "FLEURS", "asr_fleurs_3b"), ("asr", "3B", "TEDLIUM", "ted_3b"),
         ("asr", "Voxtral", "test-clean", "asr_ls_clean_voxtral"),
         ("asr", "Voxtral", "test-other", "asr_ls_other_voxtral"), ("asr", "Voxtral", "FLEURS", "asr_fleurs_voxtral"),
         ("asr", "Voxtral", "TEDLIUM", "ted_voxtral"),
         ("asr", "Phi-4", "test-clean", "asr_ls_clean_phi4"), ("asr", "Phi-4", "test-other", "asr_ls_other_phi4"),
         ("asr", "Phi-4", "FLEURS", "asr_fleurs_phi4"), ("asr", "Phi-4", "TEDLIUM", "ted_phi4"),
         ("asr", "30B", "test-clean", "asr_ls_clean_30b"), ("asr", "30B", "test-other", "asr_ls_other_30b"),
         ("asr", "30B", "FLEURS", "asr_fleurs_30b"), ("asr", "30B", "TEDLIUM", "ted_30b")]
rng = np.random.default_rng(0)
rows = []
for task, model, bench, fn in CELLS:
    p = os.path.join(D, fn + ".json")
    if not os.path.exists(p):
        print(f"[missing] {fn}"); continue
    d = json.load(open(p))
    if task == "mcq":
        P = d["per_item"]
        for op in ("conservative", "aggressive"):
            if op not in P or "stage12" not in P[op]: continue
            keys = sorted(P[op]["stage12"]); n = len(keys)
            val = lambda a: np.array([P[op][a][k] for k in keys], float)
            o = val("stage12"); idx = rng.integers(0, n, (B, n))
            res = {}
            for x in MCQ_BASE:
                if x not in P[op]: continue
                v = val(x); m = (o - v)[idx].mean(1)
                res[x] = (v.mean(), o.mean() - v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), m)
            rows.append((task, model, bench, op, o.mean(), val("full").mean() if "full" in P[op] else np.nan, n, res,
                         sorted(set(P[op]) - set(MCQ_BASE) - {"stage12", "full"})))
    else:
        pc = d.get("per_clip") or d["per_talk"]; keys = sorted(pc); n = len(keys)   # TEDLIUM: talks
        w = np.array([pc[k]["w"] for k in keys], float); arms = set(pc[keys[0]]) - {"w"}
        E = lambda a: np.array([pc[k][a] for k in keys], float)
        idx = rng.integers(0, n, (B, n)); ww = w[idx].sum(1)
        kps = sorted({a.rsplit("_", 1)[1] for a in arms if a.startswith(OURS + "_")}, key=float, reverse=True)
        if len(kps) < 2:   # one keep cannot be assigned to a budget
            print(f"[skip] {fn}: {OURS} at {len(kps)} keep(s), needs both budgets"); continue
        for op, kp in zip(("conservative", "aggressive"), kps):
            eo = E(f"{OURS}_{kp}"); res = {}
            for x in ASR_BASE:
                if f"{x}_{kp}" not in arms: continue
                ev = E(f"{x}_{kp}"); m = (ev[idx].sum(1) - eo[idx].sum(1)) / ww
                res[x] = (ev.sum() / w.sum(), (ev.sum() - eo.sum()) / w.sum(), np.percentile(m, 2.5), np.percentile(m, 97.5), m)
            rows.append((task, model, bench, op, eo.sum() / w.sum(), E("full").sum() / w.sum(), n, res,
                         sorted(a for a in arms if a.endswith("_" + kp) and a.rsplit("_", 1)[0] not in ASR_BASE + (OURS,))))

def tag(lo, hi):
    return "W" if lo > 0 else ("L" if hi < 0 else "T")

print("per cell (adv > 0: ours better; ASR in WER, MCQ in accuracy)")
for task, model, bench, op, o, f, n, res, other in rows:
    if not res: continue
    best = min(res, key=lambda x: res[x][1])          # the baseline closest to (or ahead of) ours
    v, a, lo, hi, _ = res[best]
    dart = res.get("dart")
    print(f"{task} {model:7s} {bench:10s} {op[:4]} n={n:4d} full {f:.3f} ours {o:.3f} | best {best} {v:.3f} "
          f"adv {a:+.3f} [{lo:+.3f},{hi:+.3f}] {tag(lo, hi)}"
          + (f" | DART {dart[0]:.3f} adv {dart[1]:+.3f} {tag(dart[2], dart[3])}" if dart else "")
          + f" | W/T/L {sum(tag(r[2], r[3]) == 'W' for r in res.values())}/"
            f"{sum(tag(r[2], r[3]) == 'T' for r in res.values())}/{sum(tag(r[2], r[3]) == 'L' for r in res.values())}"
          + f" of {len(res)}")
for task in ("mcq", "asr"):
    for op in ("conservative", "aggressive"):
        for scope in ("core", "all"):
            for excl in (False, True):
                R = [r for r in rows if r[0] == task and r[3] == op and r[7] and (scope == "all" or r[2] in CORE)]
                if not R: continue
                lab = f"{task} {op[:4]} {scope}{' (no restart)' if excl else ''}: {len(R)} cells"
                bl = lambda res: {x: y for x, y in res.items() if not (excl and x in RESTART)}
                vb = [tag(*bl(r[7])[min(bl(r[7]), key=lambda x: bl(r[7])[x][1])][2:4]) for r in R]
                vd = [tag(*r[7]["dart"][2:4]) for r in R if "dart" in r[7]]
                print(f"\n{lab}")
                print(f"  vs best baseline W/T/L {vb.count('W')}/{vb.count('T')}/{vb.count('L')};"
                      f" vs DART {vd.count('W')}/{vd.count('T')}/{vd.count('L')}")
                if task == "mcq" and all("dart" in r[7] for r in R):
                    m = np.mean([r[7]["dart"][4] for r in R], 0)
                    print(f"  mean adv over DART {m.mean():+.4f} [{np.percentile(m, 2.5):+.4f},{np.percentile(m, 97.5):+.4f}]")
                worst = min(((r[1], r[2], x, y[1]) for r in R for x, y in bl(r[7]).items()), key=lambda t: t[3])
                print(f"  ours' largest deficit: {worst[3]:+.3f} ({worst[0]} {worst[1]}, {worst[2]})")
                trail = {}
                for r in R:
                    for x, y in bl(r[7]).items():
                        if y[1] > trail.get(x, (-9,))[0]: trail[x] = (y[1], r[1], r[2])
                print("  each baseline's largest gap behind ours: " + ", ".join(
                    f"{x} {t[0]:+.3f} ({t[1]} {t[2]})" for x, t in sorted(trail.items(), key=lambda kv: kv[1][0])))
                if op == "conservative" and not excl:
                    g = [(r[4] - r[5]) * (1 if task == "asr" else -1) for r in R]
                    print(f"  ours vs full, cost: median {np.median(g):+.3f}, max {max(g):+.3f};"
                          f" within .02 in {sum(x <= .02 for x in g)}, within .04 in {sum(x <= .04 for x in g)} of {len(g)}")
print("\nper baseline, aggressive: mean advantage of ours over the cells where it ran, and W/T/L there")
for task in ("mcq", "asr"):
    for scope in ("core", "all"):
        R = [r for r in rows if r[0] == task and r[3] == "aggressive" and r[7] and (scope == "all" or r[2] in CORE)]
        for r in R:   # HeadRouter with uniform head weights on every model (released weights exist only for 3B)
            u = r[7].get("headrouter_uni_cont") if r[1] == "3B" else r[7].get("headrouter_cont")
            if u is not None: r[7]["HR_uniform_cont"] = u
        print(f"  {task} {scope} ({len(R)} cells)")
        for x in sorted({x for r in R for x in r[7]}):
            ms = [r[7][x] for r in R if x in r[7]]; m = np.mean([y[4] for y in ms], 0)
            t = [tag(y[2], y[3]) for y in ms]
            print(f"    {x:20s} n={len(ms):2d}  mean adv {m.mean():+.4f} [{np.percentile(m, 2.5):+.4f},{np.percentile(m, 97.5):+.4f}]"
                  f"  W/T/L {t.count('W')}/{t.count('T')}/{t.count('L')}")
print("\nother arms present (not counted):")
for task, model, bench, op, o, f, n, res, other in rows:
    print(f"  {task} {model} {bench} {op[:4]}: baselines {sorted(res)}; other {other[:12]}")
