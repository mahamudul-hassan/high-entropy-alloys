import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from minlp import solve_game_equilibrium
from game import invaders, replicator_run, classify, constitution

D = Data("M1")
for idx, f in [(2, 0.6), (3, 0.55), (3, 0.6), (3, 0.9), (4, 0.95)]:
    P = HEAProblem(KNOWN_ALLOYS[idx], D)
    T = f * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    sol, sys, hist = solve_game_equilibrium(lambda ph: P.system(T, ph), P.c_known, time_limit=2.0)
    inv = invaders(sys, sol, tol_df=-1e-6)
    st = replicator_run(P.system(T), P.c_known, n_starts=20, steps=4000, seed=idx)
    gbest = min(st, key=lambda s: s["G"])
    print(f"{KNOWN_ALLOYS[idx]['name']:<14} {f}Tm  MINLP G={sol['G']:.6f} ({constitution(classify(sol['phases']))}) "
          f"| repl min G={gbest['G']:.6f} ({constitution(classify(gbest['phases']))}) "
          f"| dG={sol['G'] - gbest['G']:+.2e} RT | invaders: {[(ph, f'{df:+.1e}') for ph, df, _, _ in inv]} "
          f"| RT={sys.RT:.0f} J/mol")
