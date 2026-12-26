"""Benchmark: can the framework regenerate 10 known HEAs?

For every alloy (element set fixed, target = experimentally observed phase):
  A. Known-composition check. The inner MINLP is run at the reported
     composition, at T = 0.8 * Tm (rule of mixtures). Recorded: predicted
     phases, Nash certificate, ESS margin, 20-start replicator validation,
     and the independent VEC rule.
  B. Generation. The outer optimizer (SAC or TPE) searches theta =
     (composition, T) with the MINLP inside. Each run's best theta is then
     validated outside the search: re-solve, Nash certificate, and 20
     replicator starts. A run succeeds only if everything matches the target.

usage: python run_benchmark.py [--runs 3] [--evals 30] [--variant M1] [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "results")


def parse_variant(variant):
    """'M1', 'M1@lam' or 'M1@lam@s@v0' (also M2, M3) -> (name, kwargs for Data)."""
    parts = variant.split("@")
    kw = {}
    if parts[0] in ("M4", "M5"):      # M4 = M1 + magnetic Gibbs energy; M5 = M4 + L1_2 strategy (M2)
        kw["magnetic"] = True
        if parts[0] == "M5":
            kw["l12"] = True
        parts[0] = "M1"
    if parts[0] == "M2":              # M2 = M1 + L1_2-ordered FCC strategy
        parts[0] = "M1"
        kw["l12"] = True
    if parts[0] == "M3":              # M3 = M1 + phase-specific CALPHAD L0 / B2 (MatCalc open databases)
        parts[0] = "M1"
        kw["calphad"] = True
    if parts[0] == "M3b":             # M3b = M3 restricted to pairs of 3d/Al elements (post-hoc, see M3_PROTOCOL.md 9)
        parts[0] = "M1"
        kw["calphad"] = True
        kw["calphad_els"] = ("Al", "Co", "Cr", "Cu", "Fe", "Mn", "Ni", "Ti", "V")
    if len(parts) > 1:
        kw["struct_scale"] = float(parts[1])
    if len(parts) > 3:
        kw["el_s"], kw["el_v0"] = float(parts[2]), float(parts[3])
    return parts[0], kw


def _setup(variant):
    from data import Data
    name, kw = parse_variant(variant)
    return Data(name, **kw)


def known_check(args):
    idx, variant = args
    from known_alloys import KNOWN_ALLOYS
    from problem import HEAProblem
    from game import replicator_validate
    from feasibility import vec_rule
    D = _setup(variant)
    alloy = KNOWN_ALLOYS[idx]
    P = HEAProblem(alloy, D, minlp_time=2.0)
    tm = float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    rows = []
    # scan the whole search bound for T (0.55-0.95 Tm), at the reported composition
    for f in np.round(np.arange(0.55, 0.951, 0.05), 2):
        T = f * tm
        res = P.evaluate(P.c_known, T)
        rv = replicator_validate(P.system(T), P.c_known, alloy["target"], n_starts=20, seed=idx)
        match = res["phase_score"] > 0.99 and (len(res["phases"]) == 1 or len(alloy["target"]) > 1)
        # framework vs model: certified Nash AND the MINLP state is at least as low in G as every
        # replicator equilibrium (the replicator is an independent solver of the same model)
        consistent = bool(res["certified_nash"] and res["G"] <= min(rv["G"]) + 1e-6)
        rows.append(dict(T_frac=float(f), T=T, predicted=res["constitution"], phases=res["phases"],
                         certified_nash=res["certified_nash"], framework_model_consistent=consistent,
                         ess_margin=res["margin"], replicator=f"{rv['n_converged']}/{rv['n_starts']}",
                         replicator_outcomes=sorted(set(rv["outcomes"])),
                         model_match=bool(match and consistent),
                         strict_ess_match=bool(match and consistent and rv["all_converged"])))
    d = rows[0] and P.evaluate(P.c_known, 0.8 * tm)["desc"]
    match_T = [r["T_frac"] for r in rows if r["model_match"]]
    return dict(alloy=alloy["name"], observed=alloy["observed"], Tm_mix=tm, scan=rows,
                framework_model_consistent_all=all(r["framework_model_consistent"] for r in rows),
                n_consistent=sum(r["framework_model_consistent"] for r in rows), n_T=len(rows),
                match_T_fracs=match_T, model_match_any=bool(match_T),
                strict_ess_match_any=any(r["strict_ess_match"] for r in rows),
                predicted_by_T={r["T_frac"]: r["predicted"] for r in rows},
                vec=d["VEC"], vec_rule=vec_rule(d["VEC"]), delta=d["delta"], Omega=d["Omega"], dH_mix=d["dH_mix"],
                dropped_phases=P.dropped_phases)


def search_task(args):
    idx, method, variant, runs, evals = args
    from known_alloys import KNOWN_ALLOYS
    from problem import HEAProblem
    from game import replicator_validate
    from outer import run_sac, run_tpe
    D = _setup(variant)
    alloy = KNOWN_ALLOYS[idx]
    logf = open(os.path.join(OUT, f"log_{alloy['name']}_{method}.txt"), "w")
    log = lambda s: (logf.write(s + "\n"), logf.flush())
    out = []
    for r in range(runs):
        P = HEAProblem(alloy, D, minlp_time=0.5, basin_starts=10, seed=r)
        t0 = time.time()
        if method == "SAC":
            best, hist = run_sac(P, n_evals=evals, warmup=8, seed=r, log=log)
        else:
            best, hist = run_tpe(P, n_evals=evals, warmup=8, seed=r, log=log)
        search_time = time.time() - t0
        # ---- validation, independent of the search ----
        V = HEAProblem(alloy, D, minlp_time=2.0)
        val = V.evaluate(best["c"], best["T"])
        rv = replicator_validate(V.system(best["T"]), best["c"], alloy["target"], n_starts=20, seed=100 + r)
        phase_ok = val["phase_score"] > 0.99 and (len(val["phases"]) == 1 or len(alloy["target"]) > 1)
        comp_ok = bool(np.all(best["c"] >= V.c_lo - 1e-9) and np.all(best["c"] <= V.c_hi + 1e-9))
        consistent = bool(val["certified_nash"] and val["G"] <= min(rv["G"]) + 1e-6)
        success = bool(phase_ok and consistent and rv["all_converged"] and comp_ok)
        first_hit = next((i for i, h in enumerate(hist) if h["phase_score"] > 0.99), None)
        out.append(dict(alloy=alloy["name"], method=method, run=r, success=success,
                        composition={e: round(float(x), 4) for e, x in zip(P.el, best["c"])}, T=float(best["T"]),
                        dist_to_known_at_pct=float(100 * np.max(np.abs(best["c"] - P.c_known))),
                        predicted=val["constitution"], certified_nash=val["certified_nash"],
                        framework_model_consistent=consistent,
                        ess_margin=val["margin"], replicator=f"{rv['n_converged']}/{rv['n_starts']}",
                        best_reward=float(best["reward"]), evals_to_first_target_hit=first_hit,
                        search_time_s=search_time, mean_eval_s=P.eval_time / max(P.n_evals, 1)))
        log(f"RUN {r} done success={success} pred={val['constitution']} comp={out[-1]['composition']} "
            f"T={best['T']:.0f} t={search_time:.0f}s")
    logf.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--evals", type=int, default=30)
    ap.add_argument("--variant", default="M1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--alloys", default="all")
    ap.add_argument("--known-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    from known_alloys import KNOWN_ALLOYS
    idx = list(range(len(KNOWN_ALLOYS))) if a.alloys == "all" else [int(x) for x in a.alloys.split(",")]
    t0 = time.time()
    with Pool(a.workers) as pool:
        known = pool.map(known_check, [(i, a.variant) for i in idx])
        json.dump(known, open(os.path.join(OUT, f"known_check_{a.variant}.json"), "w"), indent=1, default=float)
        print(f"known-composition check done [{time.time()-t0:.0f}s]", flush=True)
        if a.known_only:
            return
        tasks = [(i, m, a.variant, a.runs, a.evals) for i in idx for m in ("SAC", "TPE")]
        searches = [r for chunk in pool.imap_unordered(search_task, tasks) for r in chunk]
    json.dump(searches, open(os.path.join(OUT, f"search_{a.variant}.json"), "w"), indent=1, default=float)
    print(f"all done [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
