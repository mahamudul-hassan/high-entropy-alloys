"""Regression check: replicator end states given as MINLP starts must be kept (MINLP G <= replicator G)."""
import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from minlp import solve_equilibrium
from game import replicator_run

D = Data("M1")
for idx, f in [(3, 0.55), (4, 0.55), (4, 0.75), (2, 0.5)]:
    P = HEAProblem(KNOWN_ALLOYS[idx], D)
    T = f * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    sys = P.system(T)
    st = replicator_run(sys, P.c_known, n_starts=6, steps=3000)
    sol = solve_equilibrium(sys, P.c_known, time_limit=0.5,
                            starts=[{p: (d["N"], d["y"], d["eta"]) for p, d in s["phases"].items()} for s in st])
    gr = min(s["G"] for s in st)
    print(f"{KNOWN_ALLOYS[idx]['name']:<14} T={f:.2f}Tm  replicator min G={gr:.6f}  MINLP G={sol['G']:.6f}  "
          f"accepted {sol['starts_accepted']}/{sol['starts_given']}  MINLP<=repl: {sol['G'] <= gr + 1e-6}")
