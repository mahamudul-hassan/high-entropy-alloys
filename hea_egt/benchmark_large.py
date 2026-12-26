"""Large benchmark on the public MPEA dataset (Borg et al. 2020, Sci. Data 7:430;
github.com/CitrineInformatics/MPEA_dataset).

Pre-registered protocol (fixed before looking at any results):
  * One record per unique formula. The label is the majority phase family
    over all entries for that formula; formulas whose families tie are
    dropped as 'conflicting'.
  * Phase families the model can represent:
        FCC          : FCC
        BCC          : BCC, B2, BCC+B2, BCC+BCC (A2/B2 family, single structure type)
        FCC+BCC      : any mix of FCC with BCC/B2
        HCP          : anything with HCP
    Labels containing Laves, Sec., L12, sigma or Other are OUT OF SCOPE:
    the model has no intermetallic phases. They are counted, not scored.
  * Alloys containing C, B or Si are excluded (covalent/compound formers),
    as are alloys with elements missing from the SGTE / Takeuchi-Inoue data.
  * Primary metric: the model's phase family at T = 0.85 Tm (rule-of-mixtures
    melting point).
    Secondary (lenient): a match at any T in {0.65, 0.75, 0.85, 0.95} Tm.
  * Baseline: the VEC rule (Guo et al. 2011) on the same families.
  * The 10 alloys of known_alloys.py, used during model development, are
    reported separately (in-sample).

usage: python benchmark_large.py [--workers 4] [--limit N]
"""
import argparse
import json
import os
import re
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
T_FRACS = (0.65, 0.75, 0.85, 0.95)
T_PRIMARY = 0.85
EXCLUDE_EL = {"C", "B", "Si"}
IN_SAMPLE = {"CoCrFeMnNi", "CoCrFeNi", "CoCrNi", "Al0.3CoCrFeNi", "AlCoCrFeNi", "NbMoTaW", "NbMoTaVW",
             "HfNbTaTiZr", "HfNbTiZr", "DyGdHoTbY"}


def parse_formula(f):
    comp = {}
    for el, amt in re.findall(r"([A-Z][a-z]?)([0-9.]*)", f):
        comp[el] = comp.get(el, 0.0) + (float(amt) if amt else 1.0)
    return comp


def family(label):
    """Map an experimental or model phase label to a family; None = out of scope."""
    s = str(label)
    if any(t in s for t in ("Laves", "Sec", "L12", "sigma", "Other", "nan", "LIQ")):
        return None
    parts = set(s.replace(" ", "").split("+"))
    if "HCP" in parts:
        return "HCP"
    has_f = "FCC" in parts
    has_b = bool(parts & {"BCC", "B2"})
    if has_f and has_b:
        return "FCC+BCC"
    if has_f:
        return "FCC"
    if has_b:
        return "BCC"
    return None


def pred_family(constitution):
    """Family of a MODEL constitution. L1_2 is an ordered FCC, as B2 is an ordered BCC.
    (Observed labels containing L12 stay out of scope in family().)"""
    return family("+".join(sorted({"FCC" if x == "L12" else x for x in str(constitution).split("+")})))


def canonical_name(comp):
    """Name like known_alloys (elements alphabetical; ratio written if != 1)."""
    m = min(comp.values())
    parts = []
    for el in sorted(comp):
        r = comp[el] / m
        parts.append(el if abs(r - 1) < 1e-9 else f"{el}{r:g}")
    return "".join(parts)


def build_cases(D):
    df = pd.read_csv(os.path.join(HERE, "external_data", "MPEA_dataset.csv"))
    df = df.rename(columns={"FORMULA": "f", "PROPERTY: Microstructure": "ms", "PROPERTY: Processing method": "proc"})
    stats = Counter()
    cases = []
    for f, g in df.groupby("f"):
        comp = parse_formula(f)
        if set(comp) & EXCLUDE_EL:
            stats["excluded_C_B_Si"] += 1
            continue
        try:
            for a in comp:
                for b in comp:
                    if a < b:
                        D.dHmix(a, b)
                if not all(D.has_phase(e, "BCC") and D.has_phase(e, "HCP") and D.has_phase(e, "LIQ") for e in comp):
                    raise KeyError
            _ = [D.tm[e] + D.vec[e] + D.z_miedema[e] for e in comp]
        except KeyError:
            stats["excluded_missing_data"] += 1
            continue
        fams = [family(m) for m in g.ms]
        if any(x is None for x in fams) and all(x is None for x in fams):
            stats["out_of_scope_intermetallic"] += 1
            continue
        fams = [x for x in fams if x is not None]
        cnt = Counter(fams).most_common()
        if len(cnt) > 1 and cnt[0][1] == cnt[1][1]:
            stats["conflicting_labels"] += 1
            continue
        stats["scored"] += 1
        label = cnt[0][0]
        target = {"FCC": ["FCC"], "BCC": ["BCC", "B2"], "FCC+BCC": ["FCC", "BCC", "B2"], "HCP": ["HCP"]}[label]
        cases.append(dict(name=f, canon=canonical_name(comp), comp=comp, observed=label, target=target,
                          n_entries=len(g), processing=sorted({str(x) for x in g["proc"].tolist()})))
    return cases, stats


def evaluate_case(args):
    case, variant = args
    from data import Data
    from problem import HEAProblem
    from feasibility import vec_rule
    from game import constitution
    from run_benchmark import _setup
    D = _setup(variant)
    P = HEAProblem(dict(name=case["name"], comp=case["comp"], target=case["target"]), D, minlp_time=1.0)
    tm = float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    preds, certs = {}, {}
    t0 = time.time()
    for f in T_FRACS:
        try:
            r = P.evaluate(P.c_known, f * tm)
            preds[f] = pred_family(r["constitution"]) or r["constitution"]
            certs[f] = bool(r["certified_nash"])
        except Exception as e:                      # record, never hide
            preds[f] = f"ERROR:{type(e).__name__}"
            certs[f] = False
    vec = float(np.dot(P.c_known, [D.vec[e] for e in P.el]))
    vr = vec_rule(vec)
    return dict(case, comp={k: float(v) for k, v in case["comp"].items()}, pred_by_T={str(k): v for k, v in preds.items()},
                cert_by_T={str(k): v for k, v in certs.items()},
                pred_primary=preds[T_PRIMARY], match_primary=preds[T_PRIMARY] == case["observed"],
                match_any=any(p == case["observed"] for p in preds.values()),
                certified_all=all(certs.values()), vec=vec, vec_pred=vr, vec_match=vr == case["observed"],
                in_sample=case["canon"] in IN_SAMPLE, seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variant", default="M1")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from data import Data
    cases, stats = build_cases(Data(a.variant.partition("@")[0]))
    if a.limit:
        cases = cases[:a.limit]
    print("dataset filtering:", dict(stats), flush=True)
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(evaluate_case, [(c, a.variant) for c in cases])):
            res.append(r)
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(cases)} [{time.time()-t0:.0f}s]", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(stats=dict(stats), results=res), open(os.path.join(OUT, f"large_benchmark_{a.variant}.json"), "w"),
              indent=1, default=float)
    print(f"done [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
