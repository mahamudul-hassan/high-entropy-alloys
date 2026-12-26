import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from minlp import solve_game_equilibrium
from game import nash_check, replicator_run, reference_mus

np.set_printoptions(precision=5, linewidth=160)
D = Data("M1")
P = HEAProblem(KNOWN_ALLOYS[2], D)
T = 0.6 * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
sol, sys, hist = solve_game_equilibrium(lambda ph: P.system(T, ph), P.c_known, time_limit=2.0)
print("MINLP G", sol["G"], "hist", hist)
for p, d in sol["phases"].items():
    print(" ", p, round(d["N"], 5), d["y"], "kink" if sys.at_kink(p, d["y"]) else "", sys.mu(p, d["y"], d["eta"]))
print("reference mus (mu_ref, spread):", [(m, round(s, 6)) for m, s in reference_mus(sys, sol["phases"])])
print("nash_check:", nash_check(sys, sol))
st = min(replicator_run(P.system(T), P.c_known, n_starts=20, steps=4000, seed=2), key=lambda s: s["G"])
print("replicator best G", st["G"])
for p, d in st["phases"].items():
    if d["N"] > 1e-4:
        print(" ", p, round(d["N"], 5), d["y"], sys.mu(p, d["y"], d["eta"]))
