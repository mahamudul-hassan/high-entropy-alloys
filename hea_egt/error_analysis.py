"""Where does the model fail? Error rates by element presence (training split of calibration2, theta*)."""
import json
from collections import defaultdict

from benchmark_large import parse_formula

R = json.load(open("results/calibration2_M1.json"))
key = json.dumps(R["theta_star"], sort_keys=True)
rows = [r for r in R["train_rows"] if r["key"] == key]
print(f"theta* = {R['theta_star']}, train rows {len(rows)}\n")
stat = defaultdict(lambda: [0, 0])
for r in rows:
    for el in parse_formula(r["name"]):
        stat[el][0] += int(not r["match"]); stat[el][1] += 1
print("element  n_alloys  error_rate")
for el, (e, n) in sorted(stat.items(), key=lambda t: -t[1][1]):
    if n >= 8:
        print(f"  {el:3s} {n:6d}    {e / n:.2f}")
print("\nmisclassified examples (observed -> predicted):")
by = defaultdict(list)
for r in rows:
    if not r["match"]:
        by[(r["observed"], r["pred"])].append(r["name"])
for k, v in sorted(by.items(), key=lambda t: -len(t[1])):
    print(f"  {k[0]:8s} -> {k[1]:10s} n={len(v):3d}  e.g. {', '.join(v[:4])}")
