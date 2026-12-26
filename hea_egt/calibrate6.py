"""Calibration 6: XRD detection threshold (M3_PROTOCOL.md section 12). Re-runs M1 on the TRAINING split, records
phase fractions, rescores at threshold 0.05 (pre-registered) plus a descriptive sweep. Progress every 5 alloys."""
import json, os, time
from multiprocessing import Pool
import numpy as np
from benchmark_large import build_cases, IN_SAMPLE, pred_family
from calibrate import split
from calibrate4 import M1, OUT, cls

T_PRIMARY = 0.85
THR = 0.05


def run(case):
    from problem import HEAProblem
    from run_benchmark import _setup
    D = _setup(M1)
    P = HEAProblem(dict(name=case["name"], comp=case["comp"], target=case["target"]), D, minlp_time=1.0)
    tm = float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    t0 = time.time()
    try:
        r = P.evaluate(P.c_known, T_PRIMARY * tm)
        ph, cert = r["phases"], bool(r["certified_nash"])
    except Exception as e:
        ph, cert = [], False
    return dict(name=case["name"], observed=case["observed"], kind=cls(case["comp"]), phases=ph, certified=cert,
                seconds=time.time() - t0)


def fam(phases, thr):
    keep = [lab for lab, f in phases if f >= thr]
    return pred_family("+".join(sorted(set(keep)))) if keep else None


def main():
    from data import Data
    cases, _ = build_cases(Data("M1"))
    train, _ = split([c for c in cases if c["canon"] not in IN_SAMPLE])
    part = os.path.join(OUT, "calibration6_partial.jsonl")
    rows = [json.loads(l) for l in open(part)] if os.path.exists(part) else []
    done = {r["name"] for r in rows}
    todo = [c for c in train if c["name"] not in done]
    print(f"resumed {len(rows)}; {len(todo)} to go", flush=True)
    t0 = time.time()
    with Pool(4) as pool, open(part, "a") as fp:
        for k, r in enumerate(pool.imap(run, todo, chunksize=1), 1):
            rows.append(r); fp.write(json.dumps(r) + "\n"); fp.flush()
            if k % 5 == 0 or k == len(todo):
                a0 = np.mean([fam(x["phases"], 0.001) == x["observed"] for x in rows])
                a5 = np.mean([fam(x["phases"], THR) == x["observed"] for x in rows])
                print(f"[{time.time()-t0:5.0f}s] {len(rows)}/{len(train)} | acc thr0.001 {a0:.3f}  thr0.05 {a5:.3f}", flush=True)
    sweep = {}
    for thr in (0.001, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10):
        s = dict(all=float(np.mean([fam(x["phases"], thr) == x["observed"] for x in rows])))
        for k in ("3d/Al", "refractory", "other"):
            sub = [x for x in rows if x["kind"] == k]
            s[k] = float(np.mean([fam(x["phases"], thr) == x["observed"] for x in sub]))
        sweep[str(thr)] = s
    base, new = sweep["0.001"]["all"], sweep[str(THR)]["all"]
    adopt = new >= base + 0.03
    json.dump(dict(rows=rows, sweep=sweep, adopt_threshold=bool(adopt), threshold=THR),
              open(os.path.join(OUT, "calibration6_threshold.json"), "w"), indent=1)
    print(json.dumps(sweep, indent=1)); print(f"thr {THR}: {base:.3f} -> {new:.3f}; adopt = {adopt}")


if __name__ == "__main__":
    main()
