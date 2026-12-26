"""Calibration 5: post-hoc M3b (CALPHAD restricted to 3d/Al pairs) vs M1, TRAINING split only.
See M3_PROTOCOL.md section 9 (written after calibrate4). Prints progress every 2 alloys (= every 4 evaluations
here, 2 variants per alloy); rows are appended to results/calibration5_partial.jsonl (resumable)."""
import json, os, time
from multiprocessing import Pool
import numpy as np
from benchmark_large import build_cases, IN_SAMPLE
from calibrate import split
from calibrate3 import eval_one
from calibrate4 import summarise, M1, OUT

V = ("M3b@0.5@-2000@7.4", "M3b@0@-2000@7.4")


def main():
    from data import Data
    cases, _ = build_cases(Data("M1"))
    train, _ = split([c for c in cases if c["canon"] not in IN_SAMPLE])
    m1 = {r["name"]: r for r in json.load(open(os.path.join(OUT, "calibration4_M3.json")))["train_rows"]
          if r["variant"] == M1}
    part = os.path.join(OUT, "calibration5_partial.jsonl")
    rows = [json.loads(l) for l in open(part)] if os.path.exists(part) else []
    done = {(r["name"], r["variant"]) for r in rows}
    todo = [(c, v) for c in train for v in V if (c["name"], v) not in done]
    print(f"resumed {len(rows)}; {len(todo)} to go", flush=True)
    t0 = time.time()
    with Pool(4) as pool, open(part, "a") as fp:
        for k, r in enumerate(pool.imap(eval_one, todo, chunksize=1), 1):
            rows.append(r); fp.write(json.dumps(r, default=float) + "\n"); fp.flush()
            if k % 4 == 0 or k == len(todo):
                names = {x["name"] for x in rows if sum(y["name"] == x["name"] for y in rows) == len(V)}
                s = f"M1: {np.mean([m1[n]['match'] for n in names]):.3f}"
                for v in V:
                    rr = [x for x in rows if x["variant"] == v and x["name"] in names]
                    s += f"  {v[:-5]}: {np.mean([x['match'] for x in rr]):.3f}/{np.mean([x['certified'] for x in rr]):.2f}"
                print(f"[{time.time()-t0:5.0f}s] {len(names)}/{len(train)} alloys | {s}", flush=True)
    allrows = rows + list(m1.values())
    summ = summarise(allrows, train)
    best = max(V, key=lambda v: (summ[v]["accuracy"], summ[v]["certified"]))
    adopt = (summ[best]["accuracy"] >= summ[M1]["accuracy"] + 0.03
             and summ[best]["certified"] >= summ[M1]["certified"] - 0.05)
    json.dump(dict(train_rows=rows, train_summary=summ, best=best, adopt_M3b_on_train=bool(adopt),
                   note="post-hoc (M3_PROTOCOL.md section 9); needs external hold-out confirmation"),
              open(os.path.join(OUT, "calibration5_M3b.json"), "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1)); print(f"best = {best}; meets rule on train = {adopt}")


if __name__ == "__main__":
    main()
