"""Calibration 4: model M3 (phase-specific CALPHAD L0 + B2 ordering) vs M1, TRAINING split only.
Protocol pre-registered in M3_PROTOCOL.md (written before any M3 result).

usage: python calibrate4.py [--workers 4] [--test]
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
M1 = "M1@0.5@-2000@7.4"
M3S = ("M3@0.5@-2000@7.4", "M3@0@-2000@7.4", "M3@0.5@0@7.4", "M3@0@0@7.4")
REFRACTORY = {"Ti", "V", "Cr", "Zr", "Nb", "Mo", "Hf", "Ta", "W", "Re"}
D3AL = {"Al", "Co", "Cr", "Cu", "Fe", "Mn", "Ni", "Ti", "V"}


def cls(comp):
    els = set(comp)
    if els <= D3AL and els & {"Co", "Fe", "Ni", "Cu", "Mn"}:
        return "3d/Al"
    if els <= REFRACTORY:
        return "refractory"
    return "other"


def summarise(rows, cases):
    kind = {c["name"]: cls(c["comp"]) for c in cases}
    out = {}
    for v in sorted({r["variant"] for r in rows}):
        rr = [r for r in rows if r["variant"] == v]
        s = dict(accuracy=float(np.mean([r["match"] for r in rr])),
                 certified=float(np.mean([r["certified"] for r in rr])), n=len(rr),
                 errors=sum(r["pred"].startswith("ERROR") for r in rr))
        for k in ("3d/Al", "refractory", "other"):
            sub = [r for r in rr if kind[r["name"]] == k]
            if sub:
                s[f"acc_{k}"] = float(np.mean([r["match"] for r in sub])); s[f"n_{k}"] = len(sub)
        out[v] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", action="store_true", help="evaluate the test split (ONLY if M3 adopted)")
    a = ap.parse_args()
    from data import Data
    cases, _ = build_cases(Data("M1"))
    cases = [c for c in cases if c["canon"] not in IN_SAMPLE]
    train, test = split(cases)
    fn = os.path.join(OUT, "calibration4_M3.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    res["protocol"] = open(os.path.join(HERE, "M3_PROTOCOL.md"), encoding="utf-8").read()
    t0 = time.time()
    if not a.test:
        # alloy-major order: every 5 consecutive results = one alloy under all 5 variants, so the running
        # comparison is always on the same alloys. Rows are appended to a .jsonl as they finish (resumable).
        V = (M1,) + M3S
        part = os.path.join(OUT, "calibration4_partial.jsonl")
        rows = [json.loads(l) for l in open(part)] if os.path.exists(part) else []
        done = {(r["name"], r["variant"]) for r in rows}
        todo = [(c, v) for c in train for v in V if (c["name"], v) not in done]
        print(f"resumed {len(rows)} rows; {len(todo)} to go", flush=True)
        with Pool(a.workers) as pool, open(part, "a") as fp:
            for k, r in enumerate(pool.imap(eval_one, todo, chunksize=1), 1):
                rows.append(r); fp.write(json.dumps(r, default=float) + "\n"); fp.flush()
                if k % 5 == 0 or k == len(todo):
                    full = {n for n in {x["name"] for x in rows}
                            if all((n, v) in {(x["name"], x["variant"]) for x in rows} for v in V)}
                    rr = [x for x in rows if x["name"] in full]
                    acc = "  ".join(f"{v.split('@')[0]}@{'@'.join(v.split('@')[1:3])}: "
                                    f"{np.mean([x['match'] for x in rr if x['variant'] == v]):.3f}"
                                    f"/{np.mean([x['certified'] for x in rr if x['variant'] == v]):.2f}"
                                    for v in V)
                    print(f"[{time.time()-t0:5.0f}s] {len(rows)}/{len(train)*len(V)} evals, {len(full)} alloys "
                          f"| acc/cert  {acc}", flush=True)
        summ = summarise(rows, train)
        # regression check against calibration 3 (same M1 rows)
        old = {r["name"]: r for r in json.load(open(os.path.join(OUT, "calibration3_L12.json")))["train_rows"]
               if r["variant"] == M1}
        diff = [r["name"] for r in rows if r["variant"] == M1 and (r["pred"] != old[r["name"]]["pred"]
                                                                   or r["certified"] != old[r["name"]]["certified"])]
        best = max(M3S, key=lambda v: (summ[v]["accuracy"], summ[v]["certified"]))
        adopt = (summ[best]["accuracy"] >= summ[M1]["accuracy"] + 0.03
                 and summ[best]["certified"] >= summ[M1]["certified"] - 0.05)
        res.update(train_rows=rows, train_summary=summ, n_train=len(train), m1_regression_diffs=diff,
                   best_M3=best, adopt_M3=bool(adopt))
        print(json.dumps(summ, indent=1))
        print(f"M1 regression diffs vs calibration 3: {len(diff)} {diff[:5]}")
        print(f"best M3 = {best}; adopt = {adopt}")
    else:
        assert res.get("adopt_M3"), "test split may be used only if M3 was adopted on the training split"
        v = res["best_M3"]
        with Pool(a.workers) as pool:
            rows = list(pool.imap_unordered(eval_one, [(c, x) for x in (M1, v) for c in test], chunksize=1))
        res.update(test_rows=rows, test_summary=summarise(rows, test),
                   test_note="THIRD use of the test split (after calibrate.py and calibrate2.py)")
        print(json.dumps(res["test_summary"], indent=1))
    json.dump(res, open(fn, "w"), indent=1, default=float)
    print(f"[{time.time()-t0:.0f}s] -> {fn}")


if __name__ == "__main__":
    main()
