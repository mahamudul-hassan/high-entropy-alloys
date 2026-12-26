"""Discovery mode: find new single-phase BCC refractory HEAs.

Design problem (fixed before running):
  * Element pool: Ti, V, Cr, Zr, Nb, Mo, Hf, Ta, W (refractory; Al is left
    out because the model is weak for Al/B2).
  * theta in [-1,1]^18: 9 element scores and 9 composition weights. The
    alloy uses the top-5 scored elements (5 principal elements, HEA
    definition). Their composition is the weights projected onto the capped
    simplex {5% <= c_i <= 35%, sum = 1}.
  * Target: single-phase disordered BCC (A2) at BOTH T = 0.6 Tm and
    T = 0.9 Tm (rule-of-mixtures Tm), i.e. stable over a wide range.
  * Reward = mean over the two T of [phase score + 0.5 tanh(margin/0.05)]
             + 0.3 * solid-solution feasibility (Omega, delta, dH_mix)
             + 0.5 * replicator basin fraction at 0.9 Tm (10 fresh random
               starts, only when both T are on target).
  * Same budget for SAC (fixed context, gamma = 0) and TPE.
  * Validation of each run's best candidate, outside the search: MINLP
    certified at both T, MINLP G <= every replicator equilibrium,
    20/20 replicator starts reach BCC at both T, Omega/delta criteria. The
    VEC rule is reported as an independent check.
  * Novelty: each element set is compared with the MPEA dataset (Borg et
    al. 2020).

usage: python discovery.py [--runs 8] [--evals 80] [--workers 4]
"""
import argparse
import json
import os
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
POOL = ["Ti", "V", "Cr", "Zr", "Nb", "Mo", "Hf", "Ta", "W"]
K = 5
T_FRACS = (0.6, 0.9)
TARGET = ["BCC"]
VARIANT = "M1@0.5@-2000@7.4"
# lightweight objective (fixed before running): + W_LIGHT * sigmoid((RHO_REF - rho)/RHO_SCALE), rho in g/cm^3
W_LIGHT, RHO_REF, RHO_SCALE = 0.5, 9.0, 1.0
# Laves-risk flag (data-driven, NOT in the reward): an element pair is high-risk if >= 50% of the
# MPEA-dataset alloys containing it (n >= 3) report a Laves phase
LAVES_FRAC, LAVES_MIN_N = 0.5, 3
# optional Laves constraint in the search (--laves-constraint): penalty if the largest pair Laves fraction >= 25%
LAVES_LOW, LAVES_PENALTY = 0.25, 1.0


def pair_laves_table():
    """(a, b) -> fraction of MPEA-dataset alloys containing both a and b that report a Laves phase (n >= 3)."""
    import itertools
    import pandas as pd
    from benchmark_large import parse_formula
    df = pd.read_csv(os.path.join(HERE, "external_data", "MPEA_dataset.csv"))
    pair = defaultdict(lambda: [0, 0])
    for f, ms in zip(df["FORMULA"], df["PROPERTY: Microstructure"]):
        for a, b in itertools.combinations(sorted(parse_formula(f)), 2):
            pair[(a, b)][1] += 1
            pair[(a, b)][0] += int("Laves" in str(ms))
    return {p: l / n for p, (l, n) in pair.items() if n >= 3}


class DiscoveryProblem:
    def __init__(self, D, minlp_time=0.5, basin_starts=10, seed=0, laves_constraint=False):
        self.D = D
        self.laves_constraint = laves_constraint
        self.laves = pair_laves_table() if laves_constraint else {}
        self.dim = 2 * len(POOL)
        self.minlp_time = minlp_time
        self.basin_starts = basin_starts
        self._rng = np.random.default_rng(seed)
        self.n_evals, self.eval_time = 0, 0.0
        self.cache = {}

    def decode(self, u):
        from problem import project_capped_simplex
        u = np.clip(np.asarray(u, float), -1, 1)
        n = len(POOL)
        sel = sorted(np.argsort(-u[:n], kind="stable")[:K])
        w = 0.05 + (u[n:][sel] + 1) / 2 * 0.30
        c = project_capped_simplex(w, 0.05, 0.35)
        return [POOL[i] for i in sel], c

    def problem(self, els, c):
        from problem import HEAProblem
        return HEAProblem(dict(name="".join(els), comp=dict(zip(els, c)), target=TARGET), self.D,
                          minlp_time=self.minlp_time)

    def evaluate(self, els, c, basin_starts=None, basin_seed=None, with_detail=False):
        from feasibility import descriptors, feasibility_score
        from game import replicator_validate
        t0 = time.time()
        P = self.problem(els, c)
        tm = float(np.dot(c, [self.D.tm[e] for e in els]))
        per_T = []
        for f in T_FRACS:
            r = P.evaluate(c, f * tm)
            single = r["phase_score"] > 0.99 and len(r["phases"]) == 1
            per_T.append(dict(T_frac=f, T=f * tm, constitution=r["constitution"], phase_score=r["phase_score"],
                              single_bcc=bool(single), margin=r["margin"], certified=r["certified_nash"], G=r["G"]))
        desc = descriptors(els, c, self.D)
        feas, flags = feasibility_score(desc)
        ok_all = all(p["single_bcc"] for p in per_T)
        basin = 0.0
        nb = self.basin_starts if basin_starts is None else basin_starts
        if nb and ok_all:
            seed = int(self._rng.integers(1_000_000, 2_000_000)) if basin_seed is None else basin_seed
            basin = replicator_validate(P.system(T_FRACS[-1] * tm), c, TARGET, n_starts=nb, seed=seed)["rate"]
        rho = float(np.dot(c, [self.D.weight[e] for e in els]) /
                    np.dot(c, [self.D.weight[e] / self.D.density[e] for e in els]))
        light = 1.0 / (1.0 + np.exp(-(RHO_REF - rho) / RHO_SCALE))      # lightweight objective
        reward = (np.mean([p["phase_score"] + 0.5 * np.tanh(p["margin"] / 0.05) for p in per_T])
                  + 0.3 * feas + 0.5 * basin + W_LIGHT * light)
        lmax = 0.0
        if self.laves_constraint:   # data-driven Laves risk: the model itself has no Laves phase
            import itertools
            lmax = max([self.laves.get(tuple(sorted(p)), 0.0) for p in itertools.combinations(els, 2)])
            if lmax >= LAVES_LOW:
                reward -= LAVES_PENALTY
        self.n_evals += 1
        self.eval_time += time.time() - t0
        return dict(reward=float(reward), elements=els, c=c, per_T=per_T, basin=basin, feas=feas, desc=desc,
                    density=rho, laves_max=lmax,
                    phase_score=float(np.mean([p["phase_score"] for p in per_T])),
                    constitution="/".join(p["constitution"] for p in per_T), **flags)

    def __call__(self, u):
        els, c = self.decode(u)
        return self.evaluate(els, c)


def validate(D, els, c, seed):
    """Independent validation of a candidate (fresh MINLP solve with a longer limit; replicator at both T)."""
    from problem import HEAProblem
    from game import replicator_validate
    from feasibility import vec_rule
    P = HEAProblem(dict(name="".join(els), comp=dict(zip(els, c)), target=TARGET), D, minlp_time=2.0)
    tm = float(np.dot(c, [D.tm[e] for e in els]))
    rows = []
    for f in T_FRACS:
        r = P.evaluate(c, f * tm)
        rv = replicator_validate(P.system(f * tm), c, TARGET, n_starts=20, seed=seed)
        single = r["phase_score"] > 0.99 and len(r["phases"]) == 1
        consistent = bool(r["certified_nash"] and r["G"] <= min(rv["G"]) + 1e-6)
        rows.append(dict(T_frac=f, constitution=r["constitution"], single_bcc=bool(single), certified=r["certified_nash"],
                         consistent=consistent, margin=r["margin"], replicator=f"{rv['n_converged']}/20",
                         all_converged=rv["all_converged"]))
    d = P.evaluate(c, 0.9 * tm)["desc"]
    rho = float(np.dot(c, [D.weight[e] for e in els]) / np.dot(c, [D.weight[e] / D.density[e] for e in els]))
    ok = all(r["single_bcc"] and r["consistent"] and r["all_converged"] for r in rows) and d["Omega"] >= 1.1 \
        and d["delta"] <= 6.6
    return dict(rows=rows, success=bool(ok), Tm_mix=tm, density=rho, VEC=d["VEC"], vec_rule=vec_rule(d["VEC"]),
                delta=d["delta"], Omega=d["Omega"], dH_mix=d["dH_mix"])


def run_task(args):
    method, seed, evals, lc = args
    from run_benchmark import _setup
    from outer import run_sac, run_tpe
    D = _setup(VARIANT)
    prob = DiscoveryProblem(D, seed=seed, laves_constraint=lc)
    log = open(os.path.join(OUT, f"disc_log_{method}_{seed}{'_lc' if lc else ''}.txt"), "w")
    lg = lambda s: (log.write(s + "\n"), log.flush())
    t0 = time.time()
    runner = run_sac if method == "SAC" else run_tpe
    best, hist = runner(prob, n_evals=evals, warmup=15, seed=seed, log=lg)
    t_search = time.time() - t0
    # keep the top distinct candidates of this run (by reward), validate the best 3
    uniq = {}
    for h in sorted(hist, key=lambda h: -h["reward"]):
        key = tuple(h["elements"])
        if key not in uniq:
            uniq[key] = h
    out = []
    for i, (key, h) in enumerate(list(uniq.items())[:3]):
        v = validate(D, h["elements"], h["c"], seed=500 + seed * 10 + i)
        out.append(dict(method=method, seed=seed, rank=i, elements=h["elements"],
                        composition={e: round(float(x), 4) for e, x in zip(h["elements"], h["c"])},
                        reward=h["reward"], validation=v))
    first_hit = next((i for i, h in enumerate(hist) if h["phase_score"] > 0.99), None)
    lg(f"done {method} seed={seed} t={t_search:.0f}s best={best['reward']:.3f} {best['elements']}")
    log.close()
    return dict(method=method, seed=seed, search_time=t_search, best_reward=best["reward"], first_hit=first_hit,
                rewards=[h["reward"] for h in hist], candidates=out)


def novelty_table():
    """element-set -> observed microstructures in the MPEA dataset; and the data-driven Laves-risk pairs."""
    import itertools
    import pandas as pd
    from benchmark_large import parse_formula
    df = pd.read_csv(os.path.join(HERE, "external_data", "MPEA_dataset.csv"))
    known = defaultdict(set)
    pair = defaultdict(lambda: [0, 0])
    for f, ms in zip(df["FORMULA"], df["PROPERTY: Microstructure"]):
        els = sorted(parse_formula(f))
        known[tuple(els)].add(str(ms))
        for a, b in itertools.combinations(els, 2):
            pair[(a, b)][1] += 1
            pair[(a, b)][0] += int("Laves" in str(ms))
    risky = {p: (l / n, n) for p, (l, n) in pair.items() if n >= LAVES_MIN_N and l / n >= LAVES_FRAC}
    return known, risky


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--evals", type=int, default=80)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--laves-constraint", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tasks = [(m, s, a.evals, a.laves_constraint) for s in range(a.runs) for m in ("SAC", "TPE")]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(run_task, tasks))
    import itertools
    known, risky = novelty_table()
    for r in res:
        for c in r["candidates"]:
            ms = known.get(tuple(sorted(c["elements"])))
            c["in_dataset"] = bool(ms)
            c["dataset_microstructures"] = sorted(ms) if ms else []
            c["laves_risk_pairs"] = [f"{a}-{b} ({risky[(a, b)][0]:.0%} of {risky[(a, b)][1]})"
                                     for a, b in itertools.combinations(sorted(c["elements"]), 2) if (a, b) in risky]
    json.dump(dict(pool=POOL, k=K, t_fracs=T_FRACS, variant=VARIANT, laves_constraint=a.laves_constraint, light=(W_LIGHT, RHO_REF, RHO_SCALE),
                   laves_risky_pairs={f"{a}-{b}": v for (a, b), v in risky.items()}, runs=res),
              open(os.path.join(OUT, "discovery_lc.json" if a.laves_constraint else "discovery.json"), "w"), indent=1, default=float)
    print(f"done [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
