import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from minlp import solve_game_equilibrium

np.set_printoptions(precision=4, suppress=False, linewidth=160)
D = Data("M1")
P = HEAProblem(KNOWN_ALLOYS[3], D)
T = 0.6 * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
sol, sys, hist = solve_game_equilibrium(lambda ph: P.system(T, ph), P.c_known, time_limit=2.0)
print("elements", P.el, "hist", [(h["round"], round(h["G"], 6), h["n_invaders"]) for h in hist])
for p, d in sol["phases"].items():
    y, e = d["y"], d["eta"]
    print(f"{p:6s} N={d['N']:.4f} y={y}")
    if e is not None:
        print(f"        a={y + e}\n        b={y - e}")
    print(f"        mu={sys.mu(p, y, e)}")

from game import state_G
from minlp import local_polish
phs = sol["phases"]
c = P.c_known
mb = sum(d["N"] * d["y"] for d in phs.values()) - c
print("\nSCIP obj G =", sol["G"], "  true G of that state =", state_G(sys, phs), "  mass-balance err =", np.abs(mb).max())
for p, d in phs.items():
    if d["eta"] is not None:
        a, b = d["y"] + d["eta"], d["y"] - d["eta"]
        lam = np.log(a / b) - sys.W @ (a - b)
        print(p, "internal-equilibrium check, spread of ln(a/b)-W(a-b) (0 at equilibrium):", lam.max() - lam.min())
pol = local_polish(sys, c, {p: (d["N"], d["y"], d["eta"]) for p, d in phs.items()})
G_pol = state_G(sys, {p: dict(N=v[0], y=v[1], eta=v[2]) for p, v in pol.items()})
print("after local polish: G =", G_pol)
for p, v in pol.items():
    print(f"  {p:6s} N={v[0]:.4f} mu={sys.mu(p, v[1], v[2])}")
