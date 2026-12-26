"""How well does each Laves score separate Laves vs BCC-only refractory alloys? (AUC)

Alloys: MPEA dataset formulas with only refractory-pool elements, >= 4 elements,
labelled 'Laves' (any label containing Laves) or 'BCC' (BCC or BCC+BCC only).
Scores:
  physics : Laves phase fraction predicted by the game/MINLP at 0.6 Tm,
            for a few (offset, kappa) settings
  pairs   : largest pairwise Laves fraction in the dataset, computed
            leave-one-formula-out (no label leakage)
usage: python laves_auc.py [--workers 4]
"""
import argparse
import itertools
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

from benchmark_large import parse_formula

POOLSET = {"Ti", "V", "Cr", "Zr", "Nb", "Mo", "Hf", "Ta", "W"}
SETTINGS = [(-8.0, 150.0), (-11.0, 300.0), (-14.0, 600.0)]


def cases():
    df = pd.read_csv("external_data/MPEA_dataset.csv")
    lab = {}
    for f, ms in zip(df["FORMULA"], df["PROPERTY: Microstructure"]):
        comp = parse_formula(f)
        if not (set(comp) <= POOLSET and len(comp) >= 4):
            continue
        s = str(ms).replace(" ", "")
        l = "Laves" if "Laves" in s else ("BCC" if s in ("BCC", "BCC+BCC") else None)
        if l is None:
            continue
        lab.setdefault(f, set()).add(l)
    return [(f, "Laves" if "Laves" in ls else "BCC") for f, ls in lab.items()], df


def physics_score(args):
    f, off, kap = args
    from data import Data
    from problem import HEAProblem
    comp = parse_formula(f)
    D = Data("M1", struct_scale=0.5, el_s=-2000.0, el_v0=7.4, laves=True, laves_offset=off, laves_kappa=kap)
    P = HEAProblem(dict(name=f, comp=comp, target=["BCC"]), D, minlp_time=1.0)
    T = 0.6 * float(np.dot(P.c_known, [D.tm[e] for e in P.el]))
    try:
        r = P.evaluate(P.c_known, T)
        return f, off, kap, sum(x for l, x in r["phases"] if l == "LAV"), bool(r["certified_nash"])
    except Exception:
        return f, off, kap, np.nan, False


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l == 1 and not np.isnan(s)]
    neg = [s for s, l in zip(scores, labels) if l == 0 and not np.isnan(s)]
    if not pos or not neg:
        return np.nan
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cs, df = cases()
    y = [1 if l == "Laves" else 0 for _, l in cs]
    print(f"alloys: {len(cs)} (Laves {sum(y)}, BCC-only {len(y) - sum(y)})")
    # leave-one-formula-out pair fractions
    rows = [(f, sorted(parse_formula(f)), "Laves" in str(ms)) for f, ms in zip(df["FORMULA"], df["PROPERTY: Microstructure"])]
    pair_scores = []
    for f, _ in cs:
        pair = defaultdict(lambda: [0, 0])
        for g, els, lv in rows:
            if g == f:
                continue
            for p in itertools.combinations(els, 2):
                pair[p][1] += 1; pair[p][0] += int(lv)
        els = sorted(parse_formula(f))
        pair_scores.append(max([pair[p][0] / pair[p][1] for p in itertools.combinations(els, 2) if pair[p][1] >= 3],
                               default=0.0))
    print(f"pairs (leave-one-out)  AUC = {auc(pair_scores, y):.3f}")
    with Pool(a.workers) as pool:
        res = pool.map(physics_score, [(f, o, k) for o, k in SETTINGS for f, _ in cs])
    import json
    json.dump(dict(formulas=[f for f, _ in cs], labels=y, pair_scores=pair_scores,
                   physics={f"{o}/{k}": [next(s for f2, oo, kk, s, c in res if f2 == f and (oo, kk) == (o, k))
                                         for f, _ in cs] for o, k in SETTINGS}),
              open("results/laves_scores.json", "w"), default=float)
    for o, k in SETTINGS:
        sc = {f: s for f, oo, kk, s, c in res if (oo, kk) == (o, k)}
        cert = np.mean([c for f, oo, kk, s, c in res if (oo, kk) == (o, k)])
        s = [sc[f] for f, _ in cs]
        pred_pos = [x > 0.02 for x in s]
        tp = sum(p and l for p, l in zip(pred_pos, y)); fp = sum(p and not l for p, l in zip(pred_pos, y))
        print(f"physics offset={o:+.0f} kappa={k:.0f}: AUC = {auc(s, y):.3f}; predicted Laves: TP {tp}/{sum(y)}, "
              f"FP {fp}/{len(y) - sum(y)}; certified {cert:.2f}")


if __name__ == "__main__":
    main()
