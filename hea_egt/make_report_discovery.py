"""Report for results/discovery.json."""
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from benchmark_large import parse_formula  # noqa: E402

OUT = os.path.join(HERE, "results")
FILE = sys.argv[1] if len(sys.argv) > 1 else "discovery.json"
D = json.load(open(os.path.join(OUT, FILE)))
runs = D["runs"]
LOW_RISK = 0.25

# graded Laves risk: for every element pair, the fraction of MPEA-dataset alloys containing it that report Laves
_df = pd.read_csv(os.path.join(HERE, "external_data", "MPEA_dataset.csv"))
_pair = defaultdict(lambda: [0, 0])
for _f, _ms in zip(_df["FORMULA"], _df["PROPERTY: Microstructure"]):
    for a, b in itertools.combinations(sorted(parse_formula(_f)), 2):
        _pair[(a, b)][1] += 1
        _pair[(a, b)][0] += int("Laves" in str(_ms))


def laves_max(els):
    best = (0.0, "-")
    for a, b in itertools.combinations(sorted(els), 2):
        l, n = _pair.get((a, b), (0, 0))
        if n >= 3 and l / n > best[0]:
            best = (l / n, f"{a}-{b}")
    return best


print("## Discovery mode: 5-element refractory HEAs, single-phase BCC at 0.6 and 0.9 Tm, low density\n")
print(f"Pool: {', '.join(D['pool'])}; variant {D['variant']}; lightweight term w={D['light'][0]}, "
      f"rho_ref={D['light'][1]} g/cm3\n")

print("### SAC vs TPE (same budget)\n")
print("| Method | runs | best reward (mean +/- sd) | best-so-far @20 / 40 / 60 / 80 evals | validated top-3 candidates | s/run |")
print("|---|---|---|---|---|---|")
for m in ("SAC", "TPE"):
    rs = [r for r in runs if r["method"] == m]
    best = np.array([r["best_reward"] for r in rs])
    curves = np.array([np.maximum.accumulate(r["rewards"]) for r in rs])
    at = " / ".join(f"{curves[:, i - 1].mean():.3f}" for i in (20, 40, 60, 80) if i <= curves.shape[1])
    val = [c["validation"]["success"] for r in rs for c in r["candidates"]]
    print(f"| {m} | {len(rs)} | {best.mean():.3f} +/- {best.std():.3f} | {at} | {sum(val)}/{len(val)} | "
          f"{np.mean([r['search_time'] for r in rs]):.0f} |")

cands = {}
for r in runs:
    for c in r["candidates"]:
        if not c["validation"]["success"]:
            continue
        key = tuple(sorted(c["elements"]))
        found = cands.get(key, {}).get("found_by", set()) | {c["method"]}
        if key not in cands or c["reward"] > cands[key]["reward"]:
            cands[key] = dict(c)
        cands[key]["found_by"] = found
for c in cands.values():
    c["laves_max"], c["laves_pair"] = laves_max(c["elements"])

print(f"\n### Validated candidates (distinct element sets: {len(cands)})\n")
print("| Alloy (at.%) | rho (g/cm3) | Tm_mix (K) | VEC (rule) | delta % | Omega | margin 0.6/0.9 Tm (RT) | "
      "dataset | max Laves pair (dataset frac) | found by |")
print("|---|---|---|---|---|---|---|---|---|---|")
for key, c in sorted(cands.items(), key=lambda t: t[1]["validation"]["density"]):
    v = c["validation"]
    comp = " ".join(f"{e}{100 * x:.0f}" for e, x in c["composition"].items())
    mg = "/".join(f"{row['margin']:+.2f}" for row in v["rows"])
    ds = ("known: " + "; ".join(c["dataset_microstructures"])) if c["in_dataset"] else "**new**"
    lr = f"{c['laves_pair']} {c['laves_max']:.0%}" + (" (low)" if c["laves_max"] < LOW_RISK else "")
    print(f"| {comp} | {v['density']:.2f} | {v['Tm_mix']:.0f} | {v['VEC']:.2f} ({v['vec_rule']}) | {v['delta']:.2f} | "
          f"{v['Omega']:.1f} | {mg} | {ds} | {lr} | {'+'.join(sorted(c['found_by']))} |")

known = [c for c in cands.values() if c["in_dataset"]]
print(f"\nRediscovered element sets present in the dataset: {len(known)}; of these, reported BCC-only: "
      f"{sum(all(m.replace(' ', '') in ('BCC', 'BCC+BCC') for m in c['dataset_microstructures']) for c in known)}")
new = [c for c in cands.values() if not c["in_dataset"]]
low = [c for c in new if c["laves_max"] < LOW_RISK]
print(f"New element sets: {len(new)}; new with max pair Laves fraction < {LOW_RISK:.0%}: {len(low)}")
for c in sorted(low, key=lambda c: c["validation"]["density"]):
    comp = " ".join(f"{e}{100 * x:.0f}" for e, x in c["composition"].items())
    print(f"  - {comp}: rho {c['validation']['density']:.2f} g/cm3, Tm {c['validation']['Tm_mix']:.0f} K, "
          f"max Laves pair {c['laves_pair']} {c['laves_max']:.0%}")
