"""External hold-out evaluation (HOLDOUT_PROTOCOL.md). Progress every 5 evaluations; resumable via .jsonl.
usage: python eval_holdout.py [--workers 4]"""
import argparse
import csv
import json
import os
import re
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
VARIANT = "M1@0.5@-2000@7.4"
THR = 0.05


def parse_formula(f):
    """'Al7Cr20Fe13Ni60', '(FeNi)67Cr15Mn10Al5Ti3', 'FeCoNiCrAl0.25Mn0.75' -> {el: fraction}."""
    f = f.split("-")[0].strip()
    comp = {}

    def add(el, a):
        comp[el] = comp.get(el, 0.0) + a

    for m in re.finditer(r"\(([A-Za-z0-9.]+)\)([0-9.]*)|([A-Z][a-z]?)([0-9.]*)", f):
        if m.group(1):
            inner = re.findall(r"([A-Z][a-z]?)([0-9.]*)", m.group(1))
            mult = float(m.group(2) or 1)
            w = [float(a or 1) for _, a in inner]
            for (el, _), wi in zip(inner, w):
                add(el, mult * wi / sum(w))
        else:
            add(m.group(3), float(m.group(4) or 1))
    s = sum(comp.values())
    return {k: v / s for k, v in comp.items()}


def obs_family(label):
    return {"FCC+FCC": "FCC", "BCC+HCP": "HCP"}.get(label, label)


def fam(phases, thr):
    from benchmark_large import pred_family
    keep = [lab for lab, f in phases if f >= thr]
    return pred_family("+".join(sorted(set(keep)))) if keep else None


def run(args):
    key, comp, T, obs = args
    from problem import HEAProblem
    from run_benchmark import _setup
    D = _setup(VARIANT)
    target = {"FCC": ["FCC"], "BCC": ["BCC", "B2"], "FCC+BCC": ["FCC", "BCC", "B2"], "HCP": ["HCP"]}[obs]
    P = HEAProblem(dict(name=key, comp=comp, target=target), D, minlp_time=1.0)
    t0 = time.time()
    try:
        r = P.evaluate(P.c_known, T)
        ph, cert = r["phases"], bool(r["certified_nash"])
    except Exception as e:
        ph, cert = [], False
    return dict(key=key, T=T, phases=ph, certified=cert, seconds=time.time() - t0)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from data import Data
    from feasibility import descriptors, vec_rule
    D = Data("M1")
    rows, skipped = [], []
    for i, r in enumerate(csv.DictReader(open(os.path.join(HERE, "external_data", "new_holdout_all.csv"),
                                              encoding="utf-8"))):
        if r["tier"] not in ("A", "B"):
            continue
        comp = parse_formula(r["formula"])
        try:
            for e in comp:
                _ = D.tm[e] + D.vec[e]
                assert D.has_phase(e, "BCC") and D.has_phase(e, "HCP") and D.has_phase(e, "LIQ")
            for x in comp:
                for y in comp:
                    if x < y:
                        D.dHmix(x, y)
        except Exception:
            skipped.append(r["formula"])
            continue
        tm = sum(D.tm[e] * v for e, v in comp.items())
        rows.append(dict(i=i, tier=r["tier"], formula=r["formula"], comp=comp, obs=obs_family(r["label"]),
                         T=float(r["T_K"]), Tm=tm, new=not r["in_MPEA_as"], source=r["source"]))
    print(f"{len(rows)} scorable rows, skipped (missing element data): {sorted(set(skipped))}", flush=True)

    tasks = []
    for r in rows:
        tasks.append((f"{r['i']}@T", r["comp"], r["T"], r["obs"]))
        tasks.append((f"{r['i']}@085", r["comp"], 0.85 * r["Tm"], r["obs"]))
    part = os.path.join(OUT, "holdout_partial.jsonl")
    res = {json.loads(l)["key"]: json.loads(l) for l in open(part)} if os.path.exists(part) else {}
    todo = [t for t in tasks if t[0] not in res]
    print(f"resumed {len(res)}; {len(todo)} evaluations to go", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool, open(part, "a") as fp:
        for k, x in enumerate(pool.imap(run, todo, chunksize=1), 1):
            res[x["key"]] = x
            fp.write(json.dumps(x) + "\n"); fp.flush()
            if k % 5 == 0 or k == len(todo):
                done = [r for r in rows if f"{r['i']}@T" in res]
                acc = np.mean([fam(res[f"{r['i']}@T"]["phases"], THR) == r["obs"] for r in done]) if done else 0
                print(f"[{time.time()-t0:5.0f}s] {len(res)}/{len(tasks)} | model@T acc so far {acc:.3f} "
                      f"(n={len(done)})", flush=True)

    # baselines
    from sklearn.ensemble import RandomForestClassifier
    from benchmark_large import build_cases
    cases, _ = build_cases(D)

    def feats(comp):
        el = list(comp)
        d = descriptors(el, [comp[e] for e in el], D)
        return [d["VEC"], d["delta"], d["dH_mix"], d["dS_mix"], min(d["Omega"], 50), d["Tm"]]

    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0)
    rf.fit([feats(c["comp"]) for c in cases], [c["observed"] for c in cases])
    for r in rows:
        el = list(r["comp"])
        r["vec"] = vec_rule(descriptors(el, [r["comp"][e] for e in el], D)["VEC"])
        r["rf"] = rf.predict([feats(r["comp"])])[0]
        r["mT"] = fam(res[f"{r['i']}@T"]["phases"], THR)
        r["m85"] = fam(res[f"{r['i']}@085"]["phases"], THR)
        r["cert"] = res[f"{r['i']}@T"]["certified"]

    from scipy.stats import binomtest

    def summ(sel, name):
        n = len(sel)
        out = dict(n=n)
        for k in ("mT", "m85", "vec", "rf"):
            c = sum(r[k] == r["obs"] for r in sel)
            out[k] = dict(acc=c / n if n else float("nan"), ci=wilson(c, n))
        out["certified"] = float(np.mean([r["cert"] for r in sel])) if n else float("nan")
        for b in ("vec", "rf"):
            w = sum(r["mT"] == r["obs"] and r[b] != r["obs"] for r in sel)
            l = sum(r["mT"] != r["obs"] and r[b] == r["obs"] for r in sel)
            out[f"mcnemar_vs_{b}"] = dict(model_only=w, baseline_only=l,
                                          p=binomtest(w, w + l).pvalue if w + l else 1.0)
        print(f"\n== {name} (n={n})")
        for k, lab in (("mT", "model @ anneal T"), ("m85", "model @ 0.85 Tm"), ("vec", "VEC rule"),
                       ("rf", "random forest")):
            lo, hi = out[k]["ci"]
            print(f"  {lab:18s} {out[k]['acc']:.3f}  [{lo:.3f}, {hi:.3f}]")
        print(f"  certified {out['certified']:.3f};  McNemar vs VEC {out['mcnemar_vs_vec']};  vs RF {out['mcnemar_vs_rf']}")
        return out

    S = {}
    S["primary_AB_new"] = summ([r for r in rows if r["new"]], "PRIMARY: tier A+B, new compositions")
    S["A_new"] = summ([r for r in rows if r["new"] and r["tier"] == "A"], "tier A, new compositions")
    S["AB_all"] = summ(rows, "tier A+B, all rows")
    S["AB_new_refractory"] = summ([r for r in rows if r["new"] and r["obs"] in ("BCC", "HCP")
                                   and not set(r["comp"]) & {"Fe", "Co", "Ni", "Cu", "Mn"}],
                                  "new, refractory-type (no Fe/Co/Ni/Cu/Mn)")
    S["AB_new_3d"] = summ([r for r in rows if r["new"] and set(r["comp"]) & {"Fe", "Co", "Ni", "Cu", "Mn"}],
                          "new, 3d-type (contains Fe/Co/Ni/Cu/Mn)")
    # per composition (majority over conditions)
    byc = {}
    for r in [r for r in rows if r["new"]]:
        byc.setdefault(r["formula"], []).append(r["mT"] == r["obs"])
    pc = [np.mean(v) >= 0.5 for v in byc.values()]
    S["per_composition_new"] = dict(n=len(pc), acc=float(np.mean(pc)))
    print(f"\nper composition (new, majority over conditions): {np.mean(pc):.3f}  (n={len(pc)})")
    json.dump(dict(protocol=open(os.path.join(HERE, "HOLDOUT_PROTOCOL.md"), encoding="utf-8").read(),
                   summary=S, skipped=sorted(set(skipped)),
                   rows=[{k: v for k, v in r.items() if k != "comp"} for r in rows]),
              open(os.path.join(OUT, "holdout_eval.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
