import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from minlp import solve_game_equilibrium
from game import invaders, reference_mus, replicator_run, classify, constitution

np.set_printoptions(precision=4, linewidth=170)
D = Data("M1", struct_scale=0.5, el_s=-2000.0, el_v0=7.4)
for idx, f in [(4, 0.55)]:
    P = HEAProblem(KNOWN_ALLOYS[idx], D)
    T = f * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    sol, sys, hist = solve_game_equilibrium(lambda ph: P.system(T, ph), P.c_known, time_limit=2.0)
    print(f"\n{KNOWN_ALLOYS[idx]['name']} {f}Tm cert={sol.get('certified_nash')} "
          f"hist={[(h['round'], round(h['G'], 6), h['n_invaders'], round(h['spread'], 5)) for h in hist]}")
    for p, d in sol["phases"].items():
        print(f"  {p:6s} N={d['N']:.4f} zbar={d['y'] @ sys.z:.4f} kink={sys.at_kink(p, d['y'])} y={d['y']}")
    print("  invaders:", [(ph, round(df, 5)) for ph, df, _, _ in invaders(sys, sol)])
    st = sorted(replicator_run(P.system(T), P.c_known, n_starts=20, steps=4000, seed=idx), key=lambda s: s["G"])
    print(f"  replicator best G={st[0]['G']:.6f} ({constitution(classify(st[0]['phases']))}) vs MINLP {sol['G']:.6f}")

from game import state_G
print("\n--- true G check ---")
for idx, f in [(4, 0.55)]:
    P = HEAProblem(KNOWN_ALLOYS[idx], D)
    T = f * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    sol, sys, hist = solve_game_equilibrium(lambda ph: P.system(T, ph), P.c_known, time_limit=2.0)
    tg = state_G(sys, sol["phases"])
    mb = np.abs(sum(d["N"] * d["y"] for d in sol["phases"].values()) - P.c_known).max()
    print(f"{KNOWN_ALLOYS[idx]['name']} {f}: reported G={sol['G']:.6f} true G={tg:.6f} massbal={mb:.1e} status={sol['status']}")
