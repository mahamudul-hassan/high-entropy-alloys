"""Summarise results/known_check_*.json and results/search_*.json as markdown tables."""
import json
import os
import sys
from collections import defaultdict

OUT = os.path.join(os.path.dirname(__file__), "results")
variant = sys.argv[1] if len(sys.argv) > 1 else "M1"

known = json.load(open(os.path.join(OUT, f"known_check_{variant}.json")))
print(f"## A. Known composition, T scanned over the search bound 0.55-0.95 Tm (variant {variant})\n")
print("| Alloy | Observed | Model equilibrium at 0.55 / 0.65 / 0.75 / 0.85 / 0.95 Tm | Framework = model (T points) "
      "| Model = experiment at (T/Tm) | Strict ESS | VEC rule |")
print("|---|---|---|---|---|---|---|")
for k in known:
    by = k["predicted_by_T"]
    seq = " / ".join(by.get(str(f), by.get(f, "?")) for f in (0.55, 0.65, 0.75, 0.85, 0.95))
    mt = k["match_T_fracs"]
    rng = (f"{min(mt):.2f}–{max(mt):.2f}" if len(mt) > 1 else f"{mt[0]:.2f}") if mt else "none"
    print(f"| {k['alloy']} | {k['observed']} | {seq} | {k['n_consistent']}/{k['n_T']} | {rng} | "
          f"{'✔' if k['strict_ess_match_any'] else '✘'} | {k['vec_rule']} (VEC {k['vec']:.2f}) |")
n_cons = sum(k["n_consistent"] for k in known); n_tot = sum(k["n_T"] for k in known)
n_match = sum(k["model_match_any"] for k in known)
n_strict = sum(k["strict_ess_match_any"] for k in known)
fam = lambda s: "BCC" if s.startswith("BCC") else s
vec_cases = [k for k in known if k["observed"] != "HCP"]
n_vec = sum(fam(k["vec_rule"]) == fam(k["observed"]) for k in vec_cases)
print(f"\n**Framework vs model** (certified Nash and MINLP G <= every replicator equilibrium): **{n_cons}/{n_tot}** (alloy, T) points.  ")
print(f"**Model vs experiment** (observed phase reproduced at some T in the bound): **{n_match}/{len(known)}**; "
      f"strict ESS (also all 20 replicator starts): {n_strict}/{len(known)}; empirical VEC rule: {n_vec}/{len(vec_cases)}\n")

path = os.path.join(OUT, f"search_{variant}.json")
if os.path.exists(path):
    S = json.load(open(path))
    by = defaultdict(list)
    for r in S:
        by[(r["alloy"], r["method"])].append(r)
    alloys = [k["alloy"] for k in known]
    print(f"## B. Generation by search (validated runs / runs)\n")
    print("| Alloy | SAC success | TPE success | SAC evals to 1st hit | TPE evals to 1st hit | SAC s/run | TPE s/run | closest found comp. to known (at.%) |")
    print("|---|---|---|---|---|---|---|---|")
    tot = defaultdict(lambda: [0, 0])
    for a in alloys:
        row = [a]
        hits, times, dists = [], [], []
        for m in ("SAC", "TPE"):
            rs = by.get((a, m), [])
            ok = sum(r["success"] for r in rs)
            tot[m][0] += ok; tot[m][1] += len(rs)
            row.append(f"{ok}/{len(rs)}")
            fh = [r["evals_to_first_target_hit"] for r in rs if r["evals_to_first_target_hit"] is not None]
            hits.append(f"{sum(fh)/len(fh):.1f}" if fh else "–")
            times.append(f"{sum(r['search_time_s'] for r in rs)/max(len(rs),1):.0f}")
            dists += [r["dist_to_known_at_pct"] for r in rs if r["success"]]
        row += hits + times + [f"{min(dists):.1f}" if dists else "–"]
        print("| " + " | ".join(row) + " |")
    print(f"\nTotal: SAC {tot['SAC'][0]}/{tot['SAC'][1]}, TPE {tot['TPE'][0]}/{tot['TPE'][1]}\n")
    print("### Validated compositions found (one per successful run)\n")
    for r in sorted(S, key=lambda r: (r["alloy"], r["method"], r["run"])):
        if r["success"]:
            comp = " ".join(f"{e}{100*x:.0f}" for e, x in r["composition"].items())
            print(f"- {r['alloy']} [{r['method']} run {r['run']}]: {comp}  T={r['T']:.0f} K  "
                  f"→ {r['predicted']}, margin {r['ess_margin']:+.3f} RT, replicator {r['replicator']}")
