"""Iso-quality ratio: the largest compression a selector sustains within two points of full audio.

For each arm it prints two readings of 'largest': `any`, the largest ratio of any rung whose accuracy is
within the band of full audio, and `run`, the last rung of the unbroken run of such rungs from the gentlest
one; then the arm's accuracy at every rung. A ratio at the tightest rung is printed as ">=".
Usage: python iso.py <file.json> [<file.json> ...]"""
import json, sys

def ratios(d):
    ops = sorted(d["ops"], key=lambda o: -d["ops"][o][1])          # gentlest to tightest
    return ops, [1.0 / d["ops"][o][1] for o in ops]

def iso(d, arm, band=0.02):
    ops, x = ratios(d)
    g = d["grid"]
    full = g[ops[0]]["full"]["acc"]
    inside = [g[o][arm]["acc"] >= full - band - 1e-12 for o in ops]
    anyr = max([r for r, ok in zip(x, inside) if ok], default=None)
    run = None
    for r, ok in zip(x, inside):
        if not ok: break
        run = r
    return full, anyr, run, [round(g[o][arm]["acc"], 3) for o in ops]

def fmt(r, top):
    if r is None: return "---"
    return (">=%.1f" % r) if abs(r - top) < 1e-9 else "%.1f" % r

if __name__ == "__main__":
    for fn in sys.argv[1:]:
        d = json.load(open(fn))
        ops, x = ratios(d)
        arms = [a for a in d["grid"][ops[0]] if a != "full"]
        print(fn.split("/")[-1], "n=", d["n_scored"][ops[0]], "ratios", ["%.2f" % v for v in x])
        for a in arms:
            if not all(a in d["grid"][o] for o in ops): continue
            full, anyr, run, accs = iso(d, a)
            print("  %-20s full %.3f  any %-6s run %-6s  %s" % (a, full, fmt(anyr, x[-1]), fmt(run, x[-1]), accs))
