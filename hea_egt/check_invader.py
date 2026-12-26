import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from minlp import solve_game_equilibrium
from game import invaders, classify, constitution

D = Data("M1")
for idx, f in [(4, 0.65), (4, 0.55), (3, 0.5)]:
    P = HEAProblem(KNOWN_ALLOYS[idx], D)
    T = f * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    sol, sys, hist = solve_game_equilibrium(lambda ph: P.system(T, ph), P.c_known, time_limit=1.0)
    print(f"\n{KNOWN_ALLOYS[idx]['name']} {f}Tm: {constitution(classify(sol['phases']))} rounds={sol['rounds']} hist={[(h['round'], round(h['G'], 5), h['n_invaders']) for h in hist]}")
    for p, d in sol["phases"].items():
        print(f"   present {p:6s} N={d['N']:.3f} y={np.round(d['y'], 3)} eta={None if d['eta'] is None else np.round(d['eta'], 3)}")
    for ph, df, y, eta in invaders(sys, sol):
        print(f"   INVADER {ph}: DF={df:+.5f} RT  y={np.round(y, 3)}  eta={None if eta is None else np.round(eta, 3)}")
