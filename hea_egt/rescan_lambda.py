"""Re-run the stage-1 lambda scan on the TRAINING split only, with the final certificate code.

The original scan (calibrate.py) was run before the final kink-handling refinements, so its
certified fractions are out of date. Accuracy decides the calibration; this re-run checks that
the accuracies, and hence the choice of lambda, are unchanged, and updates the certified
fractions shown in Fig. 2. The test split is NOT evaluated.

usage: python rescan_lambda.py [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from benchmark_large import build_cases, IN_SAMPLE
from calibrate import split
from calibrate3 import eval_one

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from data import Data
    cases, _ = build_cases(Data("M1"))
    cases = [c for c in cases if c["canon"] not in IN_SAMPLE]
    train, _ = split(cases)
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(eval_one, [(c, f"M1@{l:g}") for l in LAMS for c in train], chunksize=1))
    acc = {f"{l:g}": float(np.mean([r["match"] for r in rows if r["variant"] == f"M1@{l:g}"])) for l in LAMS}
    cert = {f"{l:g}": float(np.mean([r["certified"] for r in rows if r["variant"] == f"M1@{l:g}"])) for l in LAMS}
    json.dump(dict(train_accuracy=acc, train_certified=cert, n_train=len(train), train_rows=rows,
                   note="training split only; final certificate code"),
              open(os.path.join(OUT, "calibration_M1_final_train.json"), "w"), indent=1, default=float)
    print(f"accuracy {acc}\ncertified {cert}\n[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
