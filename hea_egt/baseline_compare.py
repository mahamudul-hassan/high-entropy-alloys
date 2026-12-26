"""What does certification add? Compare the certified equilibrium with two uncertified baselines
on the same thermodynamic model (variant M1@0.5@-2000@7.4), for every benchmark alloy at 0.85 Tm.

Protocol (fixed before running, 2026-12-14):
  * Certified: solve_game_equilibrium (MINLP + polish + equal-payoff + invasion loop), 1 s limit.
  * Baseline A, "local NLP": one local Gibbs minimisation (SLSQP with analytic gradients) on the full
    phase set from the homogeneous start (every phase at equal amount with the alloy composition,
    order parameters 1e-3 random), i.e. a standard local minimiser without global search or certificate.
  * Baseline B, "single MINLP": one SCIP solve of the same MINLP (same time limit, same starts as
    round 0), without polish, certificate or best-response loop.
  * Reported for each baseline: fraction of alloys whose state is NOT the model's equilibrium
    (G above the certified G by more than 1e-4 RT), fraction whose predicted phase family differs from
    the certified one, and accuracy against the reported family. All 344 alloys are used; nothing
    is selected or tuned on these results.

usage: python baseline_compare.py [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
VARIANT = "M1@0.5@-2000@7.4"
T_PRIMARY = 0.85
TOL_G = 1e-4


def family_of(phases):
    from game import classify, constitution
    from benchmark_large import pred_family
    con = constitution(classify(phases))
    return con, pred_family(con) or con


def run_case(case):
    from problem import HEAProblem
    from run_benchmark import _setup
    from minlp import solve_game_equilibrium, solve_equilibrium, _polish
    from game import state_G
    from thermo import has_order
    D = _setup(VARIANT)
    P = HEAProblem(dict(name=case["name"], comp=case["comp"], target=case["target"]), D, minlp_time=1.0)
    c = P.c_known
    T = T_PRIMARY * float(np.dot(c, [D.tm[e] for e in P.el]))
    out = dict(name=case["name"], observed=case["observed"])
    try:
        t0 = time.time()
        sol, sys_c, _ = solve_game_equilibrium(lambda ph: P.system(T, ph), c, time_limit=1.0)
        out["cert_time"] = time.time() - t0
        out["cert_ok"] = bool(sol.get("certified_nash"))
        out["cert_G"] = float(sol["G"])
        out["cert_con"], out["cert_fam"] = family_of(sol["phases"])
        # baseline B: one MINLP solve, round-0 phase set, no polish / certificate
        t0 = time.time()
        sysb = P.system(T, [p for p in P.phases if "#" not in p])
        sb = solve_equilibrium(sysb, c, time_limit=1.0)
        out["minlp_time"] = time.time() - t0
        if sb["ok"]:
            out["minlp_G"] = float(sb["G"])
            out["minlp_con"], out["minlp_fam"] = family_of(sb["phases"])
        # baseline A: one local NLP from the homogeneous start on the full phase set
        t0 = time.time()
        sysa = P.system(T)
        rng = np.random.default_rng(0)
        st = {}
        for p in sysa.phases:
            e = None
            if has_order(p):
                e = 1e-3 * rng.uniform(-1, 1, len(c)) * c
                e -= e.mean()
            st[p] = (1.0 / len(sysa.phases), c.copy(), e)
        pa = _polish(sysa, c, st, {}, maxiter=500)
        out["local_time"] = time.time() - t0
        if pa:
            ph = {p: dict(N=v[0], y=v[1], eta=v[2]) for p, v in pa.items()}
            out["local_G"] = state_G(sysa, ph)
            out["local_con"], out["local_fam"] = family_of(ph)
    except Exception as ex:                       # recorded, never hidden
        out["error"] = f"{type(ex).__name__}: {ex}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from data import Data
    from benchmark_large import build_cases
    cases, _ = build_cases(Data("M1"))
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(run_case, cases, chunksize=1))
    ok = [r for r in rows if "error" not in r]
    summ = dict(n=len(rows), n_ok=len(ok), certified=float(np.mean([r["cert_ok"] for r in ok])),
                cert_accuracy=float(np.mean([r["cert_fam"] == r["observed"] for r in ok])))
    for b in ("minlp", "local"):
        have = [r for r in ok if f"{b}_G" in r]
        summ[b] = dict(
            n=len(have), failed=len(ok) - len(have),
            not_equilibrium=int(sum(r[f"{b}_G"] > r["cert_G"] + TOL_G for r in have)),
            below_certified=int(sum(r[f"{b}_G"] < r["cert_G"] - TOL_G for r in have)),
            family_differs=int(sum(r[f"{b}_fam"] != r["cert_fam"] for r in have)),
            accuracy=float(np.mean([r[f"{b}_fam"] == r["observed"] for r in have])),
            mean_time=float(np.mean([r[f"{b}_time"] for r in have])))
    summ["cert_mean_time"] = float(np.mean([r["cert_time"] for r in ok]))
    json.dump(dict(protocol=__doc__, summary=summ, rows=rows), open(os.path.join(OUT, "baseline_compare.json"), "w"),
              indent=1, default=float)
    print(json.dumps(summ, indent=1), f"\n[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
