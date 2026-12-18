"""gen_cascade.py <dir> <eval_dir> : score the free-text (GEN) and ASR->text cascade columns on MMAU-v05 / MMAR.
GEN: the shards of mcq_generate_rb.py are concatenated in shard order and scored by each benchmark's official
evaluation.py (its printed Total Accuracy is the number to quote); per-item correctness comes from the same
evaluator's string_match, so it can be paired with the likelihood-scored grid on the same rb_keys.
Cascade: per-item correctness from cascade_text_rb.py. Both are paired (bootstrap, 5,000) against the grid's
full audio and ours (stage12) at each budget, from the merged complete-set file of that model.
<dir> holds the gen_<arch>_<bench>_s<i>of<k>.json shards, cascade_<arch>_<bench>.json and the merged
mcq_<bench>_<arch>.json; <eval_dir> holds mmau/evaluation.py and mmar_eval/evaluation.py (e.g. experiments/)."""
import glob, importlib.util, json, os, re, subprocess, sys
import numpy as np
D, E = sys.argv[1], sys.argv[2]
SUB = {"mmau05": "mmau", "mmar": "mmar_eval"}
OUT = {"mmau05": "model_output", "mmar": "answer_prediction"}
MERGED = {("qwen2_5", "mmau05"): "mcq_mmau05_qwen2_5", ("qwen2_5", "mmar"): "mcq_mmar_qwen2_5",
          ("qwen3", "mmau05"): "mcq_mmau05_qwen3", ("qwen3", "mmar"): "mcq_mmar_qwen3"}
rng = np.random.default_rng(0); B = 5000

def ev_mod(b):
    s = importlib.util.spec_from_file_location("ev_" + b, os.path.join(E, SUB[b], "evaluation.py"))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def paired(a, b):      # mean(a - b) with a 95% bootstrap interval
    d = np.asarray(a, float) - np.asarray(b, float); idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1); return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

for arch in ("qwen2_5", "qwen3"):
    for b in ("mmau05", "mmar"):
        fs = sorted(glob.glob(f"{D}/gen_{arch}_{b}_s*of*.json"), key=lambda f: int(re.search(r"_s(\d+)of", f).group(1)))
        mf, cf = f"{D}/{MERGED[(arch, b)]}.json", f"{D}/cascade_{arch}_{b}.json"
        if not fs or not os.path.exists(mf) or not os.path.exists(cf):
            print(f"[skip] {arch} {b}: needs gen_{arch}_{b}_s*of*.json, {os.path.basename(mf)} and {os.path.basename(cf)} in {D}")
            continue
        rows = [r for f in fs for r in json.load(open(f))]
        keys = [r["rb_key"] for r in rows]; assert len(set(keys)) == len(keys), "duplicate rb_key"
        allf = f"{D}/gen_{arch}_{b}_all.json"; json.dump(rows, open(allf, "w"))
        o = subprocess.run([sys.executable, os.path.join(E, SUB[b], "evaluation.py"), "--input", allf],
                           capture_output=True, text=True).stdout
        tot = re.search(r"Total Accuracy: ([\d.]+)% over (\d+)", o); nop = re.search(r"No prediction count: (\d+)", o)
        groups = re.findall(r"^(sound|music|speech|mix-[a-z-]+) : ([\d.]+)% over (\d+)", o, re.M)
        sm = ev_mod(b).string_match
        gen = {r["rb_key"]: float(sm(r["answer"], r.get(OUT[b], ""), r["choices"])) for r in rows}
        P = json.load(open(mf))["per_item"]
        full_c, full_a = P["conservative"]["full"], P["aggressive"]["full"]
        same_full = all(full_c[k] == full_a[k] for k in full_c)
        cas = {r["rb_key"]: float(r["cascade"]) for r in json.load(open(cf))["recs"]}
        K = sorted(set(gen) & set(full_a) & set(cas))
        print(f"\n{arch} {b}: {len(fs)} GEN shards, {len(rows)} rows; grid items {len(full_a)}; cascade {len(cas)}; common {len(K)}; "
              f"grid full identical across budgets: {same_full}")
        print(f"  official evaluator: Total {tot.group(1)}% over {tot.group(2)}, no prediction {nop.group(1)}; "
              + ", ".join(f"{g} {a}% ({n})" for g, a, n in groups))
        g = [gen[k] for k in K]; f = [full_a[k] for k in K]; c = [cas[k] for k in K]
        agree = np.mean([gen[k] == full_a[k] for k in K])
        m, lo, hi = paired(g, f)
        print(f"  GEN (string_match) {np.mean(g):.3f} vs grid full (likelihood) {np.mean(f):.3f}: {m:+.3f} [{lo:+.3f},{hi:+.3f}], per-item agreement {agree:.3f}")
        m, lo, hi = paired(c, f)
        print(f"  cascade {np.mean(c):.3f} vs full {np.mean(f):.3f}: {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
        for op in ("conservative", "aggressive"):
            o_ = [P[op]["stage12"][k] for k in K]; m, lo, hi = paired(o_, c)
            print(f"  {op[:4]}: ours (stage12) {np.mean(o_):.3f} - cascade: {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
