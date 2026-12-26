import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from minlp import solve_game_equilibrium
from game import invaders, reference_mus, replicator_run, classify, constitution

np.set_printoptions(precision=4, linewidth=170)
D = Data("M1")
P = HEAProblem(KNOWN_ALLOYS[4], D)
for f in (0.9, 0.95):
    T = f * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    sol, sys, hist = solve_game_equilibrium(lambda ph: P.system(T, ph), P.c_known, time_limit=2.0)
    print(f"\n{f}Tm cert={sol.get('certified_nash')} hist={[(h['round'], round(h['G'], 6), h['n_invaders'], round(h['spread'], 5)) for h in hist]}")
    for p, d in sol["phases"].items():
        print(f"  {p:6s} N={d['N']:.4f} y={d['y']} kink={sys.at_kink(p, d['y'])} zbar={d['y'] @ sys.z:.4f}")
    print("  spreads:", [round(s, 5) for _, s in reference_mus(sys, sol["phases"])])
    print("  invaders:", [(ph, round(df, 5)) for ph, df, _, _ in invaders(sys, sol)])
    st = min(replicator_run(P.system(T), P.c_known, n_starts=20, steps=4000, seed=4), key=lambda s: s["G"])
    print(f"  replicator best G={st['G']:.6f} vs MINLP {sol['G']:.6f}: {constitution(classify(st['phases']))}")
    for p, d in st["phases"].items():
        if d["N"] > 1e-3:
            print(f"    {p:6s} N={d['N']:.4f} y={d['y']} zbar={d['y'] @ sys.z:.4f}")
