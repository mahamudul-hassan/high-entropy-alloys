"""Numbers for the external hold-out, the XRD detection rule and the payoff-extension tests.

Reads the stored results in ../hea_egt/results and ../hea_egt/external_data and writes
  generated/stats_extra.tex   \\newcommand macros used by main.tex and supplementary.tex
  generated/si_holdout.tex    Supplementary tables (hold-out rows, payoff-extension tests)
No number in these parts of the manuscript is typed by hand.
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
HEA = os.path.join(HERE, "..", "hea_egt")
RES = os.path.join(HEA, "results")
OUT = os.path.join(HERE, "generated")
sys.path.insert(0, HEA)


def J(name):
    return json.load(open(os.path.join(RES, name), encoding="utf-8"))


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def fam(phases, thr):
    from benchmark_large import pred_family
    keep = [lab for lab, f in phases if f >= thr]
    return pred_family("+".join(sorted(set(keep)))) if keep else None


def tex_escape(s):
    return (str(s).replace("\\", "/").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            .replace("#", "\\#").replace("~", "-").replace("°", "$^\\circ$"))


def main():
    M = {}
    # ---------------- XRD detection threshold (calibrate6) ----------------
    c6 = J("calibration6_threshold.json")
    rows6 = c6["rows"]
    a0 = [fam(r["phases"], 0.001) == r["observed"] for r in rows6]
    a5 = [fam(r["phases"], 0.05) == r["observed"] for r in rows6]
    w = sum(b and not a for a, b in zip(a0, a5)); l = sum(a and not b for a, b in zip(a0, a5))
    M.update(XrdN=len(rows6), XrdBase=pct(np.mean(a0)), XrdThr=pct(np.mean(a5)), XrdFixed=w, XrdBroken=l,
             XrdP=f"{binomtest(w, w + l).pvalue:.3f}", XrdTdal=pct(c6["sweep"]["0.05"]["3d/Al"]),
             XrdTdalBase=pct(c6["sweep"]["0.001"]["3d/Al"]), XrdOther=pct(c6["sweep"]["0.05"]["other"]),
             XrdSweepLo=pct(c6["sweep"]["0.03"]["all"]), XrdSweepHi=pct(c6["sweep"]["0.1"]["all"]))
    minor = [min(f for _, f in r["phases"]) for r in rows6
             if fam(r["phases"], 0.05) == "FCC+BCC" and r["observed"] != "FCC+BCC" and len(r["phases"]) > 1]
    M["XrdRemainMinor"] = f"{100 * np.median(minor):.0f}"
    # ---------------- payoff-extension tests ----------------
    c4 = J("calibration4_M3.json"); c5 = J("calibration5_M3b.json"); c7 = J("calibration7_M4.json")
    M.update(MthreeAcc=pct(c4["train_summary"][c4["best_M3"]]["accuracy"]),
             MthreeRefr=pct(c4["train_summary"][c4["best_M3"]]["acc_refractory"]),
             MthreeTdal=pct(c4["train_summary"][c4["best_M3"]]["acc_3d/Al"]),
             MoneRefr=pct(c4["train_summary"]["M1@0.5@-2000@7.4"]["acc_refractory"]),
             MoneTdal=pct(c4["train_summary"]["M1@0.5@-2000@7.4"]["acc_3d/Al"]),
             MoneAcc=pct(c4["train_summary"]["M1@0.5@-2000@7.4"]["accuracy"]),
             MthreebAcc=pct(c5["train_summary"][c5["best"]]["accuracy"]),
             MthreebTdal=pct(c5["train_summary"][c5["best"]]["acc_3d/Al"]))
    m1 = {r["name"]: r for r in c4["train_rows"] if r["variant"] == "M1@0.5@-2000@7.4"}
    m3b = {r["name"]: r for r in c5["train_rows"] if r["variant"] == c5["best"]}
    w = sum(m3b[n]["match"] and not m1[n]["match"] for n in m1); l = sum(m1[n]["match"] and not m3b[n]["match"] for n in m1)
    M.update(MthreebFixed=w, MthreebBroken=l, MthreebP=f"{binomtest(w, w + l).pvalue:.2f}")
    m4 = {r["name"]: r for r in c7["rows"] if r["variant"] == c7["best"]}
    M["MfourChanged"] = sum(fam(m4[n]["phases"], .05) != fam(r["phases"], .05) for n, r in
                            {r["name"]: r for r in rows6}.items())
    M["MfourAcc"] = pct(c7["summary"][c7["best"]]["accuracy"])
    M["MfourSzeroAcc"] = pct(c7["summary"]["M4@0@0@7.4"]["accuracy"])
    cb = json.load(open(os.path.join(RES, "calphad_baseline.json")))
    from calphad_baseline import fam_of
    for d, key in (("mc_fe", "Fe"), ("mc_ni", "Ni")):
        rr = [r for r in cb if r["db"] == d]
        M[f"Calph{key}Strict"] = pct(np.mean([r["match_strict"] for r in rr]))
        solid = []
        for r in rr:
            sol = {p: f for p, f in r["phases"].items() if not p.startswith("LIQUID")}
            s = sum(sol.values()) or 1
            solid.append(fam_of([p for p, f in sol.items() if f / s > 0.02], True) == r["observed"])
        M[f"Calph{key}Solid"] = pct(np.mean(solid))
        M[f"Calph{key}Liq"] = sum(r["phases"].get("LIQUID", 0) > 0.02 for r in rr)
    M["CalphN"] = len([r for r in cb if r["db"] == "mc_fe"])
    # ---------------- external hold-out ----------------
    H = J("holdout_eval.json")
    S = H["summary"]
    P = S["primary_AB_new"]
    rows = H["rows"]
    new = [r for r in rows if r["new"]]
    M.update(HoN=P["n"], HoComp=S["per_composition_new"]["n"], HoModel=pct(P["mT"]["acc"]),
             HoModelCI=f"{100 * P['mT']['ci'][0]:.1f}--{100 * P['mT']['ci'][1]:.1f}",
             HoEightFive=pct(P["m85"]["acc"]), HoVEC=pct(P["vec"]["acc"]),
             HoVECCI=f"{100 * P['vec']['ci'][0]:.1f}--{100 * P['vec']['ci'][1]:.1f}",
             HoMcB=P["mcnemar_vs_vec"]["model_only"], HoMcC=P["mcnemar_vs_vec"]["baseline_only"],
             HoP=f"{P['mcnemar_vs_vec']['p']:.2f}", HoCert=pct(P["certified"]),
             HoPerComp=pct(S["per_composition_new"]["acc"]),
             HoAN=S["A_new"]["n"], HoAModel=pct(S["A_new"]["mT"]["acc"]), HoAVEC=pct(S["A_new"]["vec"]["acc"]),
             HoAllN=S["AB_all"]["n"], HoAllModel=pct(S["AB_all"]["mT"]["acc"]), HoAllVEC=pct(S["AB_all"]["vec"]["acc"]),
             HoRefrN=S["AB_new_refractory"]["n"], HoRefrModel=pct(S["AB_new_refractory"]["mT"]["acc"]),
             HoRefrVEC=pct(S["AB_new_refractory"]["vec"]["acc"]),
             HoTdN=S["AB_new_3d"]["n"], HoTdModel=pct(S["AB_new_3d"]["mT"]["acc"]),
             HoTdVEC=pct(S["AB_new_3d"]["vec"]["acc"]))
    err = [r for r in new if r["mT"] != r["obs"]]
    M["HoErr"] = len(err)
    M["HoErrFB"] = sum(r["mT"] == "FCC+BCC" and r["obs"] in ("FCC", "BCC") for r in err)
    M["HoErrVecAlso"] = sum(r["vec"] != r["obs"] for r in err)
    allrows = list(csv.DictReader(open(os.path.join(HEA, "external_data", "new_holdout_all.csv"), encoding="utf-8")))
    ab = [r for r in allrows if r["tier"] in ("A", "B")]
    M["HoPapers"] = len({r["source"] for r in ab})
    M["HoRowsTotal"] = len(allrows)
    M["HoRowsOut"] = sum(r["tier"] == "OUT" for r in allrows)
    M["HoRowsExcl"] = sum(r["tier"] == "EXCLUDE" for r in allrows)
    M["HoRowsAB"] = len(ab)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "stats_extra.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by compute_stats_extra.py -- do not edit by hand\n")
        for k, v in M.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    # ---------------- SI tables ----------------
    with open(os.path.join(OUT, "si_holdout.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by compute_stats_extra.py -- do not edit by hand\n")
        fh.write("\\begin{table}[H]\\centering\\footnotesize\n\\caption{\\textbf{Payoff extensions tested on the "
                 "training split.} Accuracy of the predicted phase family at $0.85\\,T_\\mathrm{m}$ ($n=" +
                 str(len(rows6)) + "$ training alloys). Each extension was pre-registered with an adoption rule "
                 "(gain of at least 3 percentage points) before it was run.}\n\\label{tab:si-payoff}\n"
                 "\\begin{tabular}{p{6.2cm}rrrl}\n\\toprule\nModel & All & 3d/Al & Refractory & Decision\\\\\n\\midrule\n")
        t4 = c4["train_summary"]
        fh.write(f"M1 (reference) & {M['MoneAcc']} & {M['MoneTdal']} & {M['MoneRefr']} & --\\\\\n")
        fh.write(f"M1 + XRD detection rule (phases $\\ge5\\%$) & {M['XrdThr']} & {M['XrdTdal']} & {M['MoneRefr']} & adopted\\\\\n")
        fh.write(f"M2: + L1$_2$ ordered FCC strategy & \\CalThreeMTwoAcc & -- & -- & not adopted\\\\\n")
        fh.write(f"M3: + phase-specific CALPHAD $L_0$ and B2 energies & {M['MthreeAcc']} & {M['MthreeTdal']} & {M['MthreeRefr']} & not adopted\\\\\n")
        fh.write(f"M3b: M3 restricted to 3d/Al pairs (post hoc) & {M['MthreebAcc']} & {M['MthreebTdal']} & {pct(c5['train_summary'][c5['best']]['acc_refractory'])} & not adopted\\\\\n")
        fh.write(f"M4: + magnetic Gibbs energy (SGTE) & {M['MfourAcc']} & {pct(c7['summary'][c7['best']]['acc_3d/Al'])} & {pct(c7['summary'][c7['best']]['acc_refractory'])} & not adopted\\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")
        # hold-out rows
        fh.write("\\begingroup\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{longtable}{p{4.3cm}llrrp{1.7cm}p{3.6cm}}\n"
                 "\\caption{\\textbf{External hold-out of heat-treated alloys (tiers A and B).} Observed phase family, "
                 "anneal temperature and time, and the predictions of the model at the anneal temperature and of the "
                 "VEC rule. New: composition absent from the MPEA dataset. Sources are listed in the data file.}"
                 "\\label{tab:si-holdout}\\\\\n\\toprule\nAlloy & Tier & New & $T$ (K) & $t$ (h) & Observed & Model / VEC\\\\\n"
                 "\\midrule\\endhead\n")
        for r in sorted(rows, key=lambda r: (not r["new"], r["source"], r["formula"], r["T"])):
            ok = "\\checkmark" if r["mT"] == r["obs"] else "$\\times$"
            fh.write(f"{tex_escape(r['formula'])} & {r['tier']} & {'yes' if r['new'] else 'no'} & {r['T']:.0f} & "
                     f"{tex_escape(next((x['time_h'] for x in ab if x['formula'] == r['formula'] and float(x['T_K']) == r['T']), ''))} & "
                     f"{tex_escape(r['obs'])} & {tex_escape(r['mT'])} {ok} / {tex_escape(r['vec'])}\\\\\n")
        fh.write("\\bottomrule\n\\end{longtable}\\endgroup\n")
    print(json.dumps(M, indent=0))


if __name__ == "__main__":
    main()
