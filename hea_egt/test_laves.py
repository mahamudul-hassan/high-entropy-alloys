"""Regression (Laves off = unchanged) + Laves-on behaviour on dataset alloys with/without Laves."""
import sys
import numpy as np
import pandas as pd

from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from benchmark_large import parse_formula
from game import replicator_validate

off, kap = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (0.0, 150.0)
kw = dict(struct_scale=0.5, el_s=-2000.0, el_v0=7.4)

print("--- regression: Laves OFF, known alloys at 0.85 Tm ---")
D0 = Data("M1", **kw)
for a in KNOWN_ALLOYS[:2] + KNOWN_ALLOYS[5:7]:
    P = HEAProblem(a, D0, minlp_time=1.0)
    T = 0.85 * float(np.dot(P.c_known, [D0.tm[e] for e in P.el]))
    r = P.evaluate(P.c_known, T)
    print(f"  {a['name']:<12} {r['constitution']:<8} cert={r['certified_nash']}  phases={P.phases}")

print(f"--- Laves ON (offset={off}, kappa={kap}) ---")
D1 = Data("M1", laves=True, laves_offset=off, laves_kappa=kap, **kw)
df = pd.read_csv("external_data/MPEA_dataset.csv")
picks = []
for f, ms in zip(df["FORMULA"], df["PROPERTY: Microstructure"]):
    comp = parse_formula(f)
    if set(comp) <= {"Ti", "V", "Cr", "Zr", "Nb", "Mo", "Hf", "Ta", "W"} and len(comp) >= 4:
        lab = "Laves" if "Laves" in str(ms) else ("BCC" if str(ms).replace(" ", "") in ("BCC", "BCC+BCC") else None)
        if lab and all(p[0] != f for p in picks):
            picks.append((f, lab, comp))
rng = np.random.default_rng(0)
sel = [p for p in picks if p[1] == "Laves"][:6] + [picks[i] for i in rng.permutation(len(picks)) if picks[i][1] == "BCC"][:6]
for f, lab, comp in sel:
    P = HEAProblem(dict(name=f, comp=comp, target=["BCC"]), D1, minlp_time=1.0)
    T = 0.6 * float(np.dot(P.c_known, [D1.tm[e] for e in P.el]))
    r = P.evaluate(P.c_known, T)
    rv = replicator_validate(P.system(T), P.c_known, ["BCC"], n_starts=6, seed=1)
    print(f"  obs={lab:<5} {f:<38} model={r['constitution']:<10} {[(l, round(x, 2)) for l, x in r['phases']]} "
          f"cert={r['certified_nash']} G={r['G']:.4f} replG_min={min(rv['G']):.4f}")
