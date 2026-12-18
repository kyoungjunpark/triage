"""spdsplit.py <merged.json> <cont-pass glob> <keep>: split clips by whether the speed arm had to speed the
audio up at all (f > 1) or kept it as is (f = 1, the clip's speech tokens already fit in K), and score each
group. Reads only."""
import glob, json, sys, numpy as np
M = json.load(open(sys.argv[1])); pc = M["per_clip"]; kp = sys.argv[3]
F = {}; NV = {}; NN = {}
for f in glob.glob(sys.argv[2]):
    for r in json.load(open(f))["hyps"]:
        s = r.get("rb_speed", {}).get(kp)
        if s: F[r["key"]] = s[4]; NV[r["key"]] = s[2]; NN[r["key"]] = s[0]
keys = sorted(pc); assert all(k in F for k in keys), (len(F), len(keys))
rng = np.random.default_rng(0)
arms = ["full", f"speed_{kp}", f"s12_cont_{kp}", f"s1_cov_{kp}", f"fastvS_cont_{kp}", f"headrouter_cont_{kp}", f"dart_{kp}"]
arms = [a for a in arms if a in pc[keys[0]]]
for name, sel in (("all", keys), ("f=1 (no speed-up needed)", [k for k in keys if F[k] == 1.0]),
                  ("f>1", [k for k in keys if F[k] > 1.0])):
    if not sel: continue
    w = np.array([pc[k]["w"] for k in sel], float)
    nv = np.array([NV[k] for k in sel], float); nn = np.array([NN[k] for k in sel], float)
    print(f"{name}: {len(sel)} clips, {int(w.sum())} words, speech tokens / N = {nv.sum()/nn.sum():.3f}, "
          f"median f {np.median([F[k] for k in sel]):.2f}")
    print("   " + "  ".join(f"{a} {sum(pc[k][a] for k in sel)/w.sum():.4f}" for a in arms))
    o = np.array([pc[k][f"s12_cont_{kp}"] for k in sel], float); v = np.array([pc[k][f"speed_{kp}"] for k in sel], float)
    idx = rng.integers(0, len(sel), (5000, len(sel)))
    m = (o[idx].sum(1) - v[idx].sum(1)) / w[idx].sum(1)
    print(f"   s12_cont - speed {(o.sum()-v.sum())/w.sum():+.4f} [{np.percentile(m,2.5):+.4f},{np.percentile(m,97.5):+.4f}]")
