"""Calibration 3: does an L1_2-ordered FCC strategy (variant M2) improve the model?

Pre-registered protocol (fixed before running, 2026-12-14):
  * Motivation (training split only): 44 of 48 training errors in 3d/Al alloys
    predict FCC + BCC/B2 where one phase is observed. In M1 only BCC can
    order (B2); FCC cannot (no L1_2), which biases Al-containing alloys
    towards B2.
  * M2 = M1 + an L1_2 strategy (Bragg-Williams, sublattices 1/4 and 3/4,
    same W, G0_FCC and FCC structural curve). It adds NO fitted parameter.
    theta* = (lambda 0.5, s -2000 J/mol, v0 7.4) is kept fixed; no re-tuning.
  * Same cases, same 50/50 stratified split (seed 2026), T = 0.85 Tm.
  * Decision rule on the TRAINING split only: adopt M2 if its accuracy is
    >= 3 percentage points above M1's AND its certified fraction is at most
    5 points below M1's.
  * Only if M2 is adopted is the test split evaluated, once. This is the
    THIRD use of the test split and must be reported.

usage: python calibrate3.py [--workers 4] [--test]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from benchmark_large import build_cases, pred_family, IN_SAMPLE
from calibrate import split

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
T_PRIMARY = 0.85
VARIANTS = ("M1@0.5@-2000@7.4", "M2@0.5@-2000@7.4")


def eval_one(args):
    case, variant = args
    from problem import HEAProblem
    from run_benchmark import _setup
    D = _setup(variant)
    P = HEAProblem(dict(name=case["name"], comp=case["comp"], target=case["target"]), D, minlp_time=1.0)
    tm = float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    t0 = time.time()
    try:
        r = P.evaluate(P.c_known, T_PRIMARY * tm)
        con = r["constitution"]
        pred, cert = pred_family(con) or con, bool(r["certified_nash"])
    except Exception as e:
        con, pred, cert = "ERROR", f"ERROR:{type(e).__name__}", False
    return dict(name=case["name"], variant=variant, observed=case["observed"], constitution=con, pred=pred,
                match=pred == case["observed"], certified=cert, seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", action="store_true", help="evaluate the test split (only after adoption)")
    a = ap.parse_args()
    from data import Data
    cases, _ = build_cases(Data("M1"))
    cases = [c for c in cases if c["canon"] not in IN_SAMPLE]
    train, test = split(cases)
    fn = os.path.join(OUT, "calibration3_L12.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    t0 = time.time()
    with Pool(a.workers) as pool:
        if not a.test:
            rows = list(pool.imap_unordered(eval_one, [(c, v) for v in VARIANTS for c in train], chunksize=1))
            summ = {v: dict(accuracy=float(np.mean([r["match"] for r in rows if r["variant"] == v])),
                            certified=float(np.mean([r["certified"] for r in rows if r["variant"] == v])))
                    for v in VARIANTS}
            m1, m2 = summ[VARIANTS[0]], summ[VARIANTS[1]]
            adopt = bool(m2["accuracy"] - m1["accuracy"] >= 0.03 and m1["certified"] - m2["certified"] <= 0.05)
            res.update(protocol=__doc__, train_rows=rows, train_summary=summ, adopt_M2=adopt, n_train=len(train))
            print(f"train n={len(train)}: {summ}; adopt M2 = {adopt}  [{time.time()-t0:.0f}s]", flush=True)
        else:
            assert res.get("adopt_M2"), "the test split is evaluated only after M2 is adopted on the training split"
            rows = list(pool.imap_unordered(eval_one, [(c, VARIANTS[1]) for c in test], chunksize=1))
            res.update(test_rows=rows, test_split_use="third (first: calibrate.py, second: calibrate2.py)",
                       test_accuracy=float(np.mean([r["match"] for r in rows])),
                       test_certified=float(np.mean([r["certified"] for r in rows])))
            print(f"TEST M2: accuracy {res['test_accuracy']:.3f}, certified {res['test_certified']:.3f}  "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    json.dump(res, open(fn, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
