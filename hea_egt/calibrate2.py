"""Calibration 2: structural scale lambda + VEC electronic FCC correction (s, v0).

Pre-registered protocol (fixed before running):
  * Same cases and same 50/50 stratified split (seed 2026) as calibrate.py.
    The 10 development alloys are excluded.
  * Grid: lambda in {0, 0.5}, s in {-2000, -5000, -10000} J/mol per VEC unit,
    v0 in {7.4, 8.0}; 12 combinations. Primary metric: phase-family match at
    T = 0.85 Tm.
  * theta* = argmax train accuracy; ties -> smaller |s|, then lambda = 0.5.
  * Test accuracy is computed ONCE, with theta*, next to the VEC rule.
    NOTE: this test split was already used once (calibrate.py); this is its
    second use, and that must be reported.

usage: python calibrate2.py [--workers 4]
"""
import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from benchmark_large import build_cases, family, pred_family, IN_SAMPLE
from calibrate import split

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
GRID = [dict(lam=l, s=s, v0=v) for l, s, v in itertools.product((0.0, 0.5), (-2000.0, -5000.0, -10000.0), (7.4, 8.0))]
T_PRIMARY = 0.85


def eval_one(args):
    case, th = args
    from data import Data
    from problem import HEAProblem
    D = Data("M1", struct_scale=th["lam"], el_s=th["s"], el_v0=th["v0"])
    P = HEAProblem(dict(name=case["name"], comp=case["comp"], target=case["target"]), D, minlp_time=1.0)
    tm = float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    try:
        r = P.evaluate(P.c_known, T_PRIMARY * tm)
        pred, cert = pred_family(r["constitution"]) or r["constitution"], bool(r["certified_nash"])
    except Exception as e:
        pred, cert = f"ERROR:{type(e).__name__}", False
    return dict(name=case["name"], key=json.dumps(th, sort_keys=True), observed=case["observed"], pred=pred,
                match=pred == case["observed"], certified=cert)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from data import Data
    from feasibility import vec_rule
    cases, _ = build_cases(Data("M1"))
    cases = [c for c in cases if c["canon"] not in IN_SAMPLE]
    train, test = split(cases)
    print(f"train {len(train)}, test {len(test)}, grid {len(GRID)}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        tr = list(pool.imap_unordered(eval_one, [(c, th) for th in GRID for c in train], chunksize=2))
        keys = [json.dumps(th, sort_keys=True) for th in GRID]
        acc = {k: float(np.mean([r["match"] for r in tr if r["key"] == k])) for k in keys}
        cert = {k: float(np.mean([r["certified"] for r in tr if r["key"] == k])) for k in keys}
        for k in keys:
            print(f"  train {k}: accuracy {acc[k]:.3f}, certified {cert[k]:.3f}", flush=True)
        best_th = max(GRID, key=lambda th: (round(acc[json.dumps(th, sort_keys=True)], 6), -abs(th["s"]), th["lam"]))
        print(f"theta* = {best_th}  [{time.time()-t0:.0f}s]", flush=True)
        te = list(pool.imap_unordered(eval_one, [(c, best_th) for c in test], chunksize=2))
    D = Data("M1")
    vec_ok = [vec_rule(float(np.dot(np.array(list(c["comp"].values())) / sum(c["comp"].values()),
                                     [D.vec[e] for e in c["comp"]]))) == c["observed"] for c in test]
    fams = ("FCC", "BCC", "FCC+BCC", "HCP")
    by_fam = {f: (sum(r["match"] for r in te if r["observed"] == f), sum(r["observed"] == f for r in te)) for f in fams}
    vec_fam = {f: (sum(v for v, c in zip(vec_ok, test) if c["observed"] == f), sum(c["observed"] == f for c in test))
               for f in fams}
    test_acc = float(np.mean([r["match"] for r in te]))
    res = dict(grid=GRID, train_accuracy=acc, train_certified=cert, theta_star=best_th, test_accuracy=test_acc,
               test_certified=float(np.mean([r["certified"] for r in te])), vec_test_accuracy=float(np.mean(vec_ok)),
               test_by_family=by_fam, vec_test_by_family=vec_fam, test_split_use="second (first: calibrate.py)",
               train_rows=tr, test_rows=te)
    json.dump(res, open(os.path.join(OUT, "calibration2_M1.json"), "w"), indent=1, default=float)
    print(f"TEST (theta*={best_th}): model {test_acc:.3f} vs VEC {np.mean(vec_ok):.3f}; "
          f"certified {res['test_certified']:.3f}; by family model {by_fam}, VEC {vec_fam}")
    print(f"done [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
