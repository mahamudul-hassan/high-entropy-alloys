"""Calibration 7: magnetic Gibbs energy (M4), TRAINING split only. M3_PROTOCOL.md section 14.
Progress every 5 evaluations (one alloy x 6 variants per block of 6); resumable via .jsonl."""
import json, os, time
from multiprocessing import Pool
import numpy as np
from benchmark_large import build_cases, IN_SAMPLE
from calibrate import split
from calibrate4 import OUT, cls
from calibrate6 import fam

VARIANTS = [f"M4@{l}@{s}@7.4" for l in ("0.5", "0") for s in ("-2000", "-1000", "0")]
THR, REF = 0.05, 0.7440


def run(args):
    case, v = args
    from problem import HEAProblem
    from run_benchmark import _setup
    D = _setup(v)
    P = HEAProblem(dict(name=case["name"], comp=case["comp"], target=case["target"]), D, minlp_time=1.0)
    tm = float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    t0 = time.time()
    try:
        r = P.evaluate(P.c_known, 0.85 * tm)
        ph, cert = r["phases"], bool(r["certified_nash"])
    except Exception as e:
        ph, cert = [], False
    return dict(name=case["name"], variant=v, observed=case["observed"], kind=cls(case["comp"]), phases=ph,
                certified=cert, seconds=time.time() - t0)


def main():
    from data import Data
    cases, _ = build_cases(Data("M1"))
    train, _ = split([c for c in cases if c["canon"] not in IN_SAMPLE])
    part = os.path.join(OUT, "calibration7_partial.jsonl")
    rows = [json.loads(l) for l in open(part)] if os.path.exists(part) else []
    done = {(r["name"], r["variant"]) for r in rows}
    todo = [(c, v) for c in train for v in VARIANTS if (c["name"], v) not in done]
    print(f"resumed {len(rows)}; {len(todo)} to go", flush=True)
    t0 = time.time()
    with Pool(4) as pool, open(part, "a") as fp:
        for k, r in enumerate(pool.imap(run, todo, chunksize=1), 1):
            rows.append(r); fp.write(json.dumps(r) + "\n"); fp.flush()
            if k % 5 == 0 or k == len(todo):
                names = {x["name"] for x in rows}
                full = [n for n in names if sum(x["name"] == n for x in rows) == len(VARIANTS)]
                s = "  ".join(f"{v[3:]}: {np.mean([fam(x['phases'], THR) == x['observed'] for x in rows if x['variant'] == v and x['name'] in full]):.3f}"
                              for v in VARIANTS) if full else ""
                print(f"[{time.time()-t0:5.0f}s] {len(rows)}/{len(train)*len(VARIANTS)} evals, {len(full)} alloys | {s}", flush=True)
    summ = {}
    for v in VARIANTS:
        rr = [x for x in rows if x["variant"] == v]
        summ[v] = dict(accuracy=float(np.mean([fam(x["phases"], THR) == x["observed"] for x in rr])),
                       certified=float(np.mean([x["certified"] for x in rr])), n=len(rr),
                       **{f"acc_{k}": float(np.mean([fam(x["phases"], THR) == x["observed"] for x in rr if x["kind"] == k]))
                          for k in ("3d/Al", "refractory", "other")})
    m1cert = float(np.mean([r["certified"] for r in json.load(open(os.path.join(OUT, "calibration6_threshold.json")))["rows"]]))
    best = max(VARIANTS, key=lambda v: (summ[v]["accuracy"], summ[v]["certified"]))
    adopt = summ[best]["accuracy"] >= REF + 0.03 and summ[best]["certified"] >= m1cert - 0.05
    json.dump(dict(rows=rows, summary=summ, best=best, adopt=bool(adopt), ref_M1_thr005=REF, m1_certified=m1cert),
              open(os.path.join(OUT, "calibration7_M4.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1)); print(f"M1 ref {REF:.4f} (cert {m1cert:.3f}); best {best}; adopt = {adopt}")


if __name__ == "__main__":
    main()
