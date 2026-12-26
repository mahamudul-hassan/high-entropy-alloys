"""Replicator validation of the PPO end states (as in the MARL-EGT paper).

For every alloy, the exponential replicator dynamics are started FROM the PPO end state (every phase kept,
absent phases seeded at 1e-10 so that they can invade) and run for 4,000 steps (dt 0.25). If PPO reached a
stable equilibrium, the replicator stays there: same phase family and Gibbs energy unchanged. If not, the
replicator moves away; its end state is compared with the certified MINLP state.

usage: python ppo_replicator_check.py results/ppo_jax_failed_50000_lr0.001.json
"""
import json
import os
import sys as _sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANT = "M1@0.5@-2000@7.4"


def main(fn):
    from data import Data
    from benchmark_large import build_cases, pred_family
    from problem import HEAProblem
    from run_benchmark import _setup
    from known_alloys import KNOWN_ALLOYS
    from game import replicator_run, classify, constitution
    D = _setup(VARIANT)
    res = json.load(open(fn))
    cases = {c["name"]: c for c in build_cases(Data("M1"))[0]}
    al03 = [x for x in KNOWN_ALLOYS if x["name"] == "Al0.3CoCrFeNi"][0]
    cases["Al0.3CoCrFeNi"] = dict(name="Al0.3CoCrFeNi", comp=al03["comp"], target=al03["target"])
    out = []
    for r in res["rows"]:
        cs = cases[r["name"]]
        P = HEAProblem(dict(name=cs["name"], comp=cs["comp"], target=cs["target"]), D, minlp_time=1.0)
        T = 0.85 * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
        sys = P.system(T)
        init = {p: (v["N"], np.array(v["y"]), None if v["eta"] is None else np.array(v["eta"]))
                for p, v in r["ppo_state"].items()}
        st = replicator_run(sys, P.c_known, init_states=[init], steps=4000)[0]
        con = constitution(classify(st["phases"]))
        fam = pred_family(con) or con
        out.append(dict(name=r["name"], observed=r["observed"], ppo_con=r["ppo_con"], ppo_fam=r["ppo_fam"],
                        ppo_G=r["ppo_G"], rep_con=con, rep_fam=fam, rep_G=st["G"], cert_G=r["cert_G"],
                        cert_fam=r["cert_fam"],
                        stays=bool(fam == r["ppo_fam"] and abs(st["G"] - r["ppo_G"]) < 1e-3)))
    n = len(out)
    summ = dict(
        n=n,
        ppo_state_stable_under_replicator=int(sum(o["stays"] for o in out)),
        replicator_moved_away=int(sum(not o["stays"] for o in out)),
        replicator_end_family_equals_certified=int(sum(o["rep_fam"] == o["cert_fam"] for o in out)),
        replicator_end_G_equals_certified=int(sum(abs(o["rep_G"] - o["cert_G"]) < 1e-4 for o in out)),
        replicator_end_below_certified=int(sum(o["rep_G"] < o["cert_G"] - 1e-4 for o in out)),
        ppo_correct=int(sum(o["ppo_fam"] == o["observed"] for o in out)),
        ppo_correct_and_stable=int(sum(o["ppo_fam"] == o["observed"] and o["stays"] for o in out)),
        replicator_end_correct=int(sum(o["rep_fam"] == o["observed"] for o in out)))
    json.dump(dict(source=fn, summary=summ, rows=out),
              open(fn.replace(".json", "_replicator.json"), "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(_sys.argv[1])
