import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from minlp import solve_game_equilibrium
from game import reference_mus

np.set_printoptions(precision=4, linewidth=170)
D = Data("M1", struct_scale=0.5, el_s=-2000.0, el_v0=7.4)
P = HEAProblem(KNOWN_ALLOYS[4], D)
T = 0.95 * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
sol, sys, hist = solve_game_equilibrium(lambda ph: P.system(T, ph), P.c_known, time_limit=2.0)
print("elements", P.el, "z", sys.z)
for p, d in sol["phases"].items():
    y, e = d["y"], d["eta"]
    mr, ml = sys.mu_range(p, y, e)
    print(f"{p:6s} N={d['N']:.5f} zbar={y @ sys.z:.6f} at_kink={sys.at_kink(p, y)}")
    print(f"   y={y}")
    if e is not None:
        print(f"   a={y + e}\n   b={y - e}")
    print(f"   mu_right={mr}\n   mu_left ={ml}")
mu, spread = reference_mus(sys, sol["phases"])[0]
print("lsq mu_ref", mu, "spread", spread)
