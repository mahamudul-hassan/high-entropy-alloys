"""Model vs VEC rule on the TEST split, by alloy class (theta* of calibration2).

Classes are defined by composition only, not by any result:
  refractory : every element in {Ti, V, Cr, Zr, Nb, Mo, Hf, Ta, W, Re} and at least
               one of {Nb, Mo, Ta, W, Hf, Zr}
  3d/Al      : everything else
"""
import json
import numpy as np

from benchmark_large import parse_formula
from data import Data
from feasibility import vec_rule

REFR = {"Ti", "V", "Cr", "Zr", "Nb", "Mo", "Hf", "Ta", "W", "Re"}
HEAVY = {"Nb", "Mo", "Ta", "W", "Hf", "Zr"}
D = Data("M1")
R = json.load(open("results/calibration2_M1.json"))
out = {}
for r in R["test_rows"]:
    comp = parse_formula(r["name"])
    cls = "refractory" if set(comp) <= REFR and set(comp) & HEAVY else "3d/Al"
    c = np.array(list(comp.values())); c = c / c.sum()
    vec = float(c @ np.array([D.vec[e] for e in comp]))
    o = out.setdefault(cls, [0, 0, 0])
    o[0] += 1; o[1] += int(r["match"]); o[2] += int(vec_rule(vec) == r["observed"])
for cls, (n, m, v) in out.items():
    print(f"{cls:11s} n={n:3d}  model {m}/{n} ({100*m/n:.1f}%)   VEC {v}/{n} ({100*v/n:.1f}%)")
