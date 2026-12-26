"""Why do CoCrNi, Al0.3CoCrFeNi and AlCoCrFeNi fail?

At the KNOWN composition, scan T over 0.40-1.00 Tm (wider than the search
bound of 0.55-0.95 Tm). Use a long MINLP time limit and more best-response
rounds. Compare the MINLP answer with the replicator, which is an
independent solver of the same model.
  - MINLP certified and agreeing with the replicator -> the framework solved
    the model exactly, so any mismatch with experiment comes from the model
    data.
  - Uncertified MINLP, or disagreement with the replicator -> a solver-side
    failure (fixable).
  - A temperature where the model matches experiment, but outside the
    bound -> a bound problem.
"""
import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from minlp import solve_game_equilibrium
from game import classify, constitution, replicator_validate

D = Data("M1")
for idx in (2, 3, 4):
    alloy = KNOWN_ALLOYS[idx]
    P = HEAProblem(alloy, D)
    tm = float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    print(f"\n{alloy['name']} (observed {alloy['observed']}), Tm_mix={tm:.0f} K, search bound T=[{0.55*tm:.0f},{0.95*tm:.0f}] K")
    for f in (0.40, 0.50, 0.55, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        T = f * tm
        sol, sys, hist = solve_game_equilibrium(lambda ph: P.system(T, ph), P.c_known, time_limit=1.0)
        cls = classify(sol["phases"])
        rv = replicator_validate(P.system(T), P.c_known, alloy["target"], n_starts=10, steps=8000)
        rep = sorted(set(rv["outcomes"]))
        agree = rep == [constitution(cls)]
        print(f"  T={f:.2f}Tm ({T:5.0f}K): MINLP={constitution(cls):<10} "
              f"{[(l, round(x, 2)) for l, x, _ in cls]} cert={sol.get('certified_nash')} rounds={sol.get('rounds')} G<=repl={sol.get('below_all_replicator')} "
              f"| replicator={rep} agree={agree}", flush=True)
