"""Report for results/large_benchmark_<variant>.json: accuracy, confusion matrix, VEC baseline."""
import json
import os
import sys
from collections import Counter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
variant = sys.argv[1] if len(sys.argv) > 1 else "M1"
D = json.load(open(os.path.join(OUT, f"large_benchmark_{variant}.json")))
R = D["results"]
FAM = ["FCC", "BCC", "FCC+BCC", "HCP"]


def acc(rows, key):
    return (sum(r[key] for r in rows), len(rows))


def fmt(t):
    return f"{t[0]}/{t[1]} ({100 * t[0] / max(t[1], 1):.1f}%)"


print(f"## Large benchmark: MPEA dataset (Borg et al. 2020), variant {variant}\n")
print("Filtering:", ", ".join(f"{k}={v}" for k, v in D["stats"].items()), "\n")
oos = [r for r in R if not r["in_sample"]]
ins = [r for r in R if r["in_sample"]]
print("| Set | n | Model @0.85 Tm (primary) | Model, any T (lenient) | VEC rule | Model certified at all T |")
print("|---|---|---|---|---|---|")
for name, rows in (("All scored", R), ("Out-of-sample", oos), ("In-sample (dev. alloys)", ins)):
    print(f"| {name} | {len(rows)} | {fmt(acc(rows, 'match_primary'))} | {fmt(acc(rows, 'match_any'))} | "
          f"{fmt(acc(rows, 'vec_match'))} | {fmt(acc(rows, 'certified_all'))} |")

print("\n### By observed family (out-of-sample, primary metric)\n")
print("| Observed | n | Model | VEC rule |")
print("|---|---|---|---|")
for f in FAM:
    rows = [r for r in oos if r["observed"] == f]
    print(f"| {f} | {len(rows)} | {fmt(acc(rows, 'match_primary'))} | {fmt(acc(rows, 'vec_match'))} |")

print("\n### Confusion matrix, model @0.85 Tm (rows = observed, columns = predicted; out-of-sample)\n")
preds = sorted({r["pred_primary"] for r in oos}, key=lambda s: (s not in FAM, FAM.index(s) if s in FAM else 9, s))
print("| obs \\ pred | " + " | ".join(preds) + " |")
print("|---|" + "---|" * len(preds))
for f in FAM:
    c = Counter(r["pred_primary"] for r in oos if r["observed"] == f)
    print(f"| {f} | " + " | ".join(str(c.get(p, 0)) for p in preds) + " |")

print("\n### Confusion matrix, VEC rule (out-of-sample)\n")
vp = ["FCC", "BCC", "FCC+BCC"]
print("| obs \\ pred | " + " | ".join(vp) + " |")
print("|---|---|---|---|")
for f in FAM:
    c = Counter(r["vec_pred"] for r in oos if r["observed"] == f)
    print(f"| {f} | " + " | ".join(str(c.get(p, 0)) for p in vp) + " |")

both = Counter((r["match_primary"], r["vec_match"]) for r in oos)
print(f"\nAgreement (out-of-sample): both right {both[(True, True)]}, model only {both[(True, False)]}, "
      f"VEC only {both[(False, True)]}, both wrong {both[(False, False)]}")
t = [r["seconds"] for r in R]
print(f"\nRuntime per alloy (4 temperatures): mean {sum(t)/len(t):.1f}s, max {max(t):.1f}s")
