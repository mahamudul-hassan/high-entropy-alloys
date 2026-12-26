"""Supplementary tables, generated from ../hea_egt/results (no hand-typed numbers).

writes generated/si_tables.tex
"""
import itertools
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "hea_egt", "results")
sys.path.insert(0, os.path.join(HERE, "..", "hea_egt"))
VAR = "M1@0.5@-2000@7.4"


def load(name):
    return json.load(open(os.path.join(RES, name)))


def chem(name):
    """LaTeX chemical formula: digits (incl. decimals) as subscripts."""
    import re
    return re.sub(r"(\d+(?:\.\d+)?)", r"$_{\1}$", name)


def comp_str(comp):
    return "".join(f"{e}$_{{{100 * x:.0f}}}$" for e, x in comp.items())


def table(caption, label, colspec, header, rows, long=False, size=r"\small"):
    out = []
    if long:
        out += [r"{" + size, r"\begin{longtable}{" + colspec + "}",
                r"\caption{" + caption + r"}\label{" + label + r"}\\", r"\toprule", header + r" \\", r"\midrule",
                r"\endfirsthead", r"\toprule", header + r" \\", r"\midrule", r"\endhead", r"\bottomrule",
                r"\endfoot"]
        out += [" & ".join(r) + r" \\" for r in rows]
        out += [r"\end{longtable}", r"}"]
    else:
        out += [r"\begin{table}[H]", r"\centering", r"\caption{" + caption + r"}", r"\label{" + label + "}", size,
                r"\begin{tabular}{" + colspec + "}", r"\toprule", header + r" \\", r"\midrule"]
        out += [" & ".join(r) + r" \\" for r in rows]
        out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n\n"


def t_known():
    K = load(f"known_check_{VAR}.json")
    rows = []
    for a in K:
        for s in a["scan"]:
            rows.append([chem(a["alloy"]) if s is a["scan"][0] else "", a["observed"] if s is a["scan"][0] else "",
                         f"{s['T_frac']:.2f}", f"{s['T']:,.0f}", s["predicted"].replace("+", " + "),
                         "yes" if s["certified_nash"] else "no",
                         "yes" if s["framework_model_consistent"] else "no",
                         f"{s['ess_margin']:+.3f}", s["replicator"]])
    return table(r"\textbf{Development alloys at every temperature.} Model equilibrium at the reported composition; "
                 r"certified: passes the best-response certificate; consistent: certified and not above the lowest of "
                 r"20 replicator end states; margin: invasion margin of the observed phase (units of $RT$; positive "
                 r"means no competing phase can invade it); replicator: starts that reached the observed phase family.",
                 "tab:si_known", "llrrlcccc",
                 r"Alloy & Observed & $T/T_\mathrm{m}$ & $T$ (K) & Model & Certified & Consistent & Margin & Replicator",
                 rows, long=True, size=r"\footnotesize")


def t_search():
    rows = []
    for m in ("SAC", "TPE"):
        pass
    S = load(f"search_{VAR}.json")
    for r in sorted(S, key=lambda r: (r["alloy"], r["method"], r["run"])):
        rows.append([chem(r["alloy"]), r["method"], str(r["run"]), comp_str(r["composition"]), f"{r['T']:,.0f}",
                     r["predicted"].replace("+", " + "), r["replicator"], "yes" if r["success"] else "no"])
    return table(r"\textbf{Inverse searches on the development alloys.} Best candidate of each run (30 evaluations) "
                 r"and its independent validation (fresh MINLP solve, 20 new replicator starts). Success requires the "
                 r"target phase at a certified, consistent equilibrium reached from all 20 starts.",
                 "tab:si_search", "llclrlcc",
                 r"Alloy & Optimizer & Run & Composition (at.\%) & $T$ (K) & Validated phase & Replicator & Success",
                 rows, long=True, size=r"\scriptsize")


def t_calib():
    c1 = load("calibration_M1_final_train.json"); c2 = load("calibration2_M1.json")
    rows = []
    for l in sorted(c1["train_accuracy"], key=float):
        rows.append(["1", f"{float(l):g}", "0", "--", f"{100 * c1['train_accuracy'][l]:.1f}",
                     f"{100 * c1['train_certified'][l]:.1f}"])
    star = json.dumps(c2["theta_star"], sort_keys=True)
    for k in sorted(c2["train_accuracy"], key=lambda k: (json.loads(k)["lam"], -json.loads(k)["s"], json.loads(k)["v0"])):
        th = json.loads(k)
        mark = r"$^\ast$" if k == star else ""
        rows.append(["2", f"{th['lam']:g}", f"{th['s'] / 1000:g}", f"{th['v0']:g}",
                     f"{100 * c2['train_accuracy'][k]:.1f}{mark}", f"{100 * c2['train_certified'][k]:.1f}"])
    return table(r"\textbf{Calibration on the training split} ($n=" + str(len({r['name'] for r in c2['train_rows']}))
                 + r"$ alloys, $0.85\,T_\mathrm{m}$). Stage 1 scanned the structural scale $\lambda$ without the VEC "
                 r"term; stage 2 scanned $\lambda$, the slope $s$ (kJ\,mol$^{-1}$ per valence electron) and the "
                 r"reference $v_0$. $^\ast$Selected parameters (highest training accuracy; ties broken by smaller "
                 r"$|s|$). Accuracy and certified fraction in \%. Stage 1 was recomputed with the final certificate; "
                 r"the certified fractions of stage 2 come from the run used for the selection, made with an earlier "
                 r"version of the certificate (with the final code the selected setting is certified at "
                 + f"{100 * [v for k, v in load('calibration3_L12.json')['train_summary'].items() if k.startswith('M1')][0]['certified']:.1f}"
                 + r"\%). Accuracies decide the selection.",
                 "tab:si_calib", "ccccrr", r"Stage & $\lambda$ & $s$ & $v_0$ & Accuracy & Certified", rows)


def t_confusion():
    from benchmark_large import parse_formula
    from data import Data
    from feasibility import vec_rule
    c2 = load("calibration2_M1.json")
    D = Data("M1")
    fams = ["FCC", "BCC", "FCC+BCC", "HCP"]
    cm, cv = Counter(), Counter()
    for r in c2["test_rows"]:
        comp = parse_formula(r["name"]); c = np.array(list(comp.values()), float); c /= c.sum()
        v = vec_rule(float(c @ np.array([D.vec[e] for e in comp])))
        cm[(r["observed"], r["pred"] if r["pred"] in fams else "other")] += 1
        cv[(r["observed"], v)] += 1
    cols = fams + ["other"]
    rows = []
    for o in fams:
        rows.append([o, str(sum(cm[(o, p)] for p in cols))] + [str(cm[(o, p)]) for p in cols]
                    + [str(cv[(o, p)]) for p in fams[:3]])
    return table(r"\textbf{Confusion matrices on the test split} ($n=" + str(len(c2["test_rows"])) + r"$). Rows: "
                 r"reported family; columns: predicted family for the game model and for the VEC rule (which never "
                 r"predicts HCP). ``Other'' collects model states outside the four families (for example liquid).",
                 "tab:si_conf", "lr|rrrrr|rrr",
                 r" & & \multicolumn{5}{c|}{Game model} & \multicolumn{3}{c}{VEC rule} \\ "
                 r"Observed & $n$ & FCC & BCC & F+B & HCP & other & FCC & BCC & F+B", rows)


def t_elements():
    from benchmark_large import parse_formula
    from data import Data
    from feasibility import vec_rule
    c2 = load("calibration2_M1.json")
    D = Data("M1")
    n, em, ev = Counter(), Counter(), Counter()
    for r in c2["test_rows"]:
        comp = parse_formula(r["name"]); c = np.array(list(comp.values()), float); c /= c.sum()
        vok = vec_rule(float(c @ np.array([D.vec[e] for e in comp]))) == r["observed"]
        for e in comp:
            n[e] += 1; em[e] += int(not r["match"]); ev[e] += int(not vok)
    els = sorted([e for e in n if n[e] >= 10], key=lambda e: em[e] / n[e])
    rows = [[e, str(n[e]), f"{100 * em[e] / n[e]:.0f}", f"{100 * ev[e] / n[e]:.0f}"] for e in els]
    return table(r"\textbf{Error rate by element on the test split.} Fraction of test alloys containing the element "
                 r"whose phase family was mispredicted, for elements present in at least ten test alloys.",
                 "tab:si_elements", "lrrr", r"Element & Alloys & Game model (\%) & VEC rule (\%)", rows)


def t_discovery():
    from discovery import pair_laves_table
    L = pair_laves_table()
    out = ""
    for fn, title in (("discovery.json", "without"), ("discovery_lc.json", "with")):
        D = load(fn)
        best = {}
        for r in D["runs"]:
            for c in r["candidates"]:
                k = tuple(sorted(c["elements"]))
                c = dict(c, method=r["method"])
                if c["validation"]["success"] and (k not in best or c["reward"] > best[k]["reward"]):
                    best[k] = c
        rows = []
        for k, c in sorted(best.items(), key=lambda kv: -kv[1]["reward"]):
            v = c["validation"]
            lmax = max(L.get(tuple(sorted(p)), 0.0) for p in itertools.combinations(c["elements"], 2))
            rows.append([comp_str(c["composition"]), c["method"], f"{c['reward']:.3f}", f"{v['density']:.2f}",
                         f"{v['Tm_mix']:,.0f}", f"{v['VEC']:.2f}", f"{v['delta']:.2f}", f"{100 * lmax:.0f}",
                         "yes" if c.get("in_dataset") else "no"])
        out += table(r"\textbf{Validated discovery candidates " + title + r" the Laves-risk penalty.} Best validated "
                     r"composition for each distinct element set, over all runs of both optimizers. Laves: largest "
                     r"element-pair Laves fraction in the MPEA dataset (\%); dataset: the element set occurs in the "
                     r"MPEA dataset.", "tab:si_disc_" + ("lc" if title == "with" else "free"), "lcrrrrrrc",
                     r"Composition (at.\%) & Optimizer & Reward & $\rho$ (g\,cm$^{-3}$) & $T_\mathrm{m}$ (K) & VEC & "
                     r"$\delta$ (\%) & Laves & Dataset", rows, size=r"\footnotesize")
    return out


def t_baseline():
    bc = load("baseline_compare.json")
    rows_all = [r for r in bc["rows"] if "error" not in r]
    fams = ["FCC", "BCC", "FCC+BCC", "HCP"]
    rows = []
    for name, key in (("Certified (this work)", "cert"), ("Single MINLP solve", "minlp"), ("Local minimization", "local")):
        h = [r for r in rows_all if f"{key}_fam" in r]
        if key == "cert":
            noneq, diff, fail = "--", "--", "0"
        else:
            noneq = f"{sum(r[f'{key}_G'] > r['cert_G'] + 1e-4 for r in h)} ({100 * np.mean([r[f'{key}_G'] > r['cert_G'] + 1e-4 for r in h]):.0f}\\%)"
            diff = f"{sum(r[f'{key}_fam'] != r['cert_fam'] for r in h)}"
            fail = str(len(rows_all) - len(h))
        acc = 100 * np.mean([r[f"{key}_fam"] == r["observed"] for r in h])
        byf = [f"{100 * np.mean([r[f'{key}_fam'] == r['observed'] for r in h if r['observed'] == f]):.0f}"
               if any(r["observed"] == f for r in h) else "--" for f in fams]
        t = np.mean([r[f"{key}_time"] for r in h])
        rows.append([name, fail, str(len(h)), noneq, diff, f"{acc:.1f}"] + byf + [f"{t:.1f}"])
    return table(r"\textbf{Certified equilibrium versus uncertified solvers on the same model} (all "
                 + str(len(rows_all)) + r" benchmark alloys, $0.85\,T_\mathrm{m}$). Failed: no mass-balanced "
                 r"state returned; off-equilibrium: Gibbs energy above the certified state by more than $10^{-4}RT$; "
                 r"family changed: predicted phase family differs from the certified one. Accuracy against the "
                 r"reported family, overall and by reported family (\%), is computed over the alloys each method "
                 r"solved. Time: mean wall time per alloy (s).",
                 "tab:si_baseline", "lrrrrr|rrrr|r",
                 r"Method & Failed & Solved & Off-eq. & Changed & Acc. & FCC & BCC & F+B & HCP & Time",
                 rows, size=r"\footnotesize")


def main():
    os.makedirs(os.path.join(HERE, "generated"), exist_ok=True)
    cwd = os.getcwd()
    os.chdir(os.path.join(HERE, "..", "hea_egt"))
    try:
        parts = [t_calib(), t_confusion(), t_elements(), t_known(), t_search(), t_discovery(), t_baseline()]
    finally:
        os.chdir(cwd)
    open(os.path.join(HERE, "generated", "si_tables.tex"), "w", encoding="utf-8").write("".join(parts))
    print("wrote generated/si_tables.tex")


if __name__ == "__main__":
    main()
