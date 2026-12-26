"""Calibrate the structural-term scale lambda on a TRAINING split; report the TEST split once.

Pre-registered protocol (fixed before running):
  * Data: the scored cases of benchmark_large.py (MPEA dataset). The 10
    development alloys are excluded from both splits.
  * Split: 50/50, stratified by observed family, fixed seed 2026.
  * Grid: lambda in {0, 0.25, 0.5, 0.75, 1.0}. Primary metric: phase-family
    match at T = 0.85 Tm.
  * lambda* = argmax train accuracy (ties -> lambda closer to 1, i.e. the
    published model).
  * The test accuracy is computed once, with lambda*, and compared with the
    VEC rule on the same test set.

usage: python calibrate.py [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from benchmark_large import build_cases, family, IN_SAMPLE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
T_PRIMARY = 0.85


def split(cases, seed=2026):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for fam in sorted({c["observed"] for c in cases}):
        grp = [c for c in cases if c["observed"] == fam]
        idx = rng.permutation(len(grp))
        h = len(grp) // 2
        train += [grp[i] for i in idx[:h]]
        test += [grp[i] for i in idx[h:]]
    return train, test


def eval_one(args):
    case, lam = args
    from data import Data
    from problem import HEAProblem
    D = Data("M1", struct_scale=lam)
    P = HEAProblem(dict(name=case["name"], comp=case["comp"], target=case["target"]), D, minlp_time=1.0)
    tm = float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    try:
        r = P.evaluate(P.c_known, T_PRIMARY * tm)
        pred, cert = family(r["constitution"]) or r["constitution"], bool(r["certified_nash"])
    except Exception as e:
        pred, cert = f"ERROR:{type(e).__name__}", False
    return dict(name=case["name"], lam=lam, observed=case["observed"], pred=pred, match=pred == case["observed"],
                certified=cert)


def run(pool, cases, lams):
    jobs = [(c, l) for l in lams for c in cases]
    return list(pool.imap_unordered(eval_one, jobs, chunksize=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from data import Data
    from feasibility import vec_rule
    cases, _ = build_cases(Data("M1"))
    cases = [c for c in cases if c["canon"] not in IN_SAMPLE]
    train, test = split(cases)
    print(f"train {len(train)}, test {len(test)}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        tr = run(pool, train, GRID)
        acc = {l: np.mean([r["match"] for r in tr if r["lam"] == l]) for l in GRID}
        cert = {l: np.mean([r["certified"] for r in tr if r["lam"] == l]) for l in GRID}
        for l in GRID:
            print(f"  train lambda={l:.2f}: accuracy {acc[l]:.3f}, certified {cert[l]:.3f}  [{time.time()-t0:.0f}s]", flush=True)
        best = max(GRID, key=lambda l: (round(acc[l], 6), -abs(l - 1.0)))
        print(f"lambda* = {best}", flush=True)
        te = run(pool, test, [best])
    D = Data("M1")
    vec_ok = [vec_rule(float(np.dot(np.array(list(c["comp"].values())) / sum(c["comp"].values()),
                                     [D.vec[e] for e in c["comp"]]))) == c["observed"] for c in test]
    test_acc = float(np.mean([r["match"] for r in te]))
    by_fam = {f: (sum(r["match"] for r in te if r["observed"] == f), sum(r["observed"] == f for r in te))
              for f in ("FCC", "BCC", "FCC+BCC", "HCP")}
    vec_fam = {f: (sum(v for v, c in zip(vec_ok, test) if c["observed"] == f), sum(c["observed"] == f for c in test))
               for f in ("FCC", "BCC", "FCC+BCC", "HCP")}
    res = dict(grid=GRID, train_accuracy={str(k): float(v) for k, v in acc.items()},
               train_certified={str(k): float(v) for k, v in cert.items()}, lambda_star=best,
               test_accuracy=test_acc, test_certified=float(np.mean([r["certified"] for r in te])),
               vec_test_accuracy=float(np.mean(vec_ok)), test_by_family=by_fam, vec_test_by_family=vec_fam,
               n_train=len(train), n_test=len(test), train_rows=tr, test_rows=te)
    json.dump(res, open(os.path.join(OUT, "calibration_M1.json"), "w"), indent=1, default=float)
    print(f"TEST (lambda*={best}): model {test_acc:.3f} vs VEC {np.mean(vec_ok):.3f}; by family model {by_fam}, VEC {vec_fam}")
    print(f"done [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
