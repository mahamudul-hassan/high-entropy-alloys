"""Statistics for the paper, computed from ../hea_egt/results, written as LaTeX macros.

Outputs
  generated/stats.json   all numbers (for checking)
  generated/stats.tex    \\newcommand macros used by main.tex, so no number is typed by hand

Tests (all two-sided, alpha = 0.05):
  * model vs VEC rule on the same test alloys: exact McNemar test (binomial on the
    discordant pairs; paired binary outcomes, no normality assumption). Subgroup
    tests (refractory, 3d/Al; defined post hoc) are Holm-adjusted.
  * SAC vs TPE final best reward (8 runs each): exact two-sided Mann-Whitney U
    (small n, no normality assumption).
  * proportions: Wilson 95% confidence intervals.
  * AUC: stratified bootstrap (5,000 resamples) 95% percentile intervals.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "hea_egt", "results")
OUT = os.path.join(HERE, "generated")
sys.path.insert(0, os.path.join(HERE, "..", "hea_egt"))
os.makedirs(OUT, exist_ok=True)
VARIANT = "M1@0.5@-2000@7.4"
REFR = {"Ti", "V", "Cr", "Zr", "Nb", "Mo", "Hf", "Ta", "W", "Re"}
HEAVY = {"Nb", "Mo", "Ta", "W", "Hf", "Zr"}


def load(name):
    return json.load(open(os.path.join(RES, name), encoding="utf-8"))


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * p, 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def mcnemar(model_ok, vec_ok):
    b = sum(m and not v for m, v in zip(model_ok, vec_ok))
    c = sum(v and not m for m, v in zip(model_ok, vec_ok))
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)


def holm(ps):
    order = np.argsort(ps)
    adj = [0.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    pos, neg = s[y == 1], s[y == 0]
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def boot_auc(s, y, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    s, y = np.asarray(s, float), np.asarray(y, int)
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n):
        idx = np.r_[rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))]
        vals.append(auc(s[idx], y[idx]))
    return np.percentile(vals, [2.5, 97.5]).tolist()


def main():
    from benchmark_large import parse_formula
    from data import Data
    from feasibility import vec_rule
    S = {}

    # ---- framework vs model consistency ----
    known = load(f"known_check_{VARIANT}.json")
    S["cons_known_n"] = sum(k["n_T"] for k in known)
    S["cons_known_k"] = sum(k["n_consistent"] for k in known)
    search = load(f"search_{VARIANT}.json")
    S["cons_search_n"] = len(search)
    S["cons_search_k"] = sum(bool(r.get("framework_model_consistent")) for r in search)
    S["search_sac_k"] = sum(r["success"] for r in search if r["method"] == "SAC")
    S["search_tpe_k"] = sum(r["success"] for r in search if r["method"] == "TPE")
    S["search_runs_each"] = sum(r["method"] == "SAC" for r in search)
    big = load(f"large_benchmark_{VARIANT}.json")["results"]
    pts = [v for r in big for v in r["cert_by_T"].values()]
    S["cons_large_n"], S["cons_large_k"] = len(pts), int(sum(pts))
    S["large_alloys"] = len(big)
    S["known_match_k"] = sum(k["model_match_any"] for k in known)
    S["known_n"] = len(known)

    # ---- test split: model vs VEC ----
    c2 = load("calibration2_M1.json")
    D = Data("M1")
    rows = []
    for r in c2["test_rows"]:
        comp = parse_formula(r["name"])
        c = np.array(list(comp.values()), float); c /= c.sum()
        vok = vec_rule(float(c @ np.array([D.vec[e] for e in comp]))) == r["observed"]
        cls = "refr" if set(comp) <= REFR and set(comp) & HEAVY else "tdal"
        rows.append((bool(r["match"]), bool(vok), cls, r["observed"]))
    groups = {"all": rows, "refr": [x for x in rows if x[2] == "refr"], "tdal": [x for x in rows if x[2] == "tdal"]}
    pvals = {}
    for g, rr in groups.items():
        n = len(rr)
        km, kv = sum(x[0] for x in rr), sum(x[1] for x in rr)
        b, cc, p = mcnemar([x[0] for x in rr], [x[1] for x in rr])
        S[f"test_{g}_n"] = n
        S[f"test_{g}_model"], S[f"test_{g}_model_lo"], S[f"test_{g}_model_hi"] = wilson(km, n)
        S[f"test_{g}_vec"], S[f"test_{g}_vec_lo"], S[f"test_{g}_vec_hi"] = wilson(kv, n)
        S[f"test_{g}_b"], S[f"test_{g}_c"], S[f"test_{g}_p"] = b, cc, p
        pvals[g] = p
    adj = holm([pvals["refr"], pvals["tdal"]])
    S["test_refr_p_holm"], S["test_tdal_p_holm"] = adj
    S["theta_lam"], S["theta_s"], S["theta_v0"] = (c2["theta_star"]["lam"], c2["theta_star"]["s"] / 1000,
                                                   c2["theta_star"]["v0"])
    S["train_n"] = c2["n_train"] if "n_train" in c2 else len({r["name"] for r in c2["train_rows"]})
    S["test_n"] = len(c2["test_rows"])

    # ---- SAC vs TPE (discovery) ----
    for tag, fname in (("free", "discovery.json"), ("lc", "discovery_lc.json")):
        Dd = load(fname)
        fin = {m: [r["best_reward"] for r in Dd["runs"] if r["method"] == m] for m in ("SAC", "TPE")}
        e20 = {m: [max(r["rewards"][:20]) for r in Dd["runs"] if r["method"] == m] for m in ("SAC", "TPE")}
        for m in ("SAC", "TPE"):
            S[f"disc_{tag}_{m}_med"] = float(np.median(fin[m]))
            S[f"disc_{tag}_{m}_min"], S[f"disc_{tag}_{m}_max"] = float(min(fin[m])), float(max(fin[m]))
            S[f"disc_{tag}_{m}_e20med"] = float(np.median(e20[m]))
            S[f"disc_{tag}_{m}_time"] = float(np.mean([r["search_time"] for r in Dd["runs"] if r["method"] == m]))
            val = [c["validation"]["success"] for r in Dd["runs"] if r["method"] == m for c in r["candidates"]]
            S[f"disc_{tag}_{m}_val_k"], S[f"disc_{tag}_{m}_val_n"] = sum(val), len(val)
        S[f"disc_{tag}_n"] = len(fin["SAC"])
        S[f"disc_{tag}_p_final"] = float(mannwhitneyu(fin["SAC"], fin["TPE"], alternative="two-sided",
                                                      method="exact").pvalue)
        S[f"disc_{tag}_p_e20"] = float(mannwhitneyu(e20["SAC"], e20["TPE"], alternative="two-sided",
                                                    method="exact").pvalue)

    # ---- Laves scores ----
    L = load("laves_scores.json")
    y = L["labels"]
    S["laves_n_pos"], S["laves_n_neg"] = int(sum(y)), int(len(y) - sum(y))
    S["laves_pair_auc"] = auc(L["pair_scores"], y)
    S["laves_pair_auc_lo"], S["laves_pair_auc_hi"] = boot_auc(L["pair_scores"], y)
    phys = []
    for k, sc in L["physics"].items():
        a = auc(sc, y)
        lo, hi = boot_auc(sc, y, seed=1)
        phys.append((k, a, lo, hi))
    S["laves_phys"] = phys
    S["laves_phys_auc_min"] = min(p[1] for p in phys)
    S["laves_phys_auc_max"] = max(p[1] for p in phys)
    s, yy = np.asarray(L["pair_scores"]), np.asarray(y)
    tp = int(((s >= 0.25) & (yy == 1)).sum()); tn = int(((s < 0.25) & (yy == 0)).sum())
    S["laves_tp"], S["laves_tn"] = tp, tn
    S["laves_sens"], S["laves_sens_lo"], S["laves_sens_hi"] = wilson(tp, int(yy.sum()))
    S["laves_spec"], S["laves_spec_lo"], S["laves_spec_hi"] = wilson(tn, int((1 - yy).sum()))
    band = (s >= 0.20) & (s < 0.25)
    S["laves_band_n"], S["laves_band_pos"] = int(band.sum()), int((band & (yy == 1)).sum())

    # ---- calibration 3 (L1_2 extension, training split only) and final-code lambda rescan ----
    c3 = load("calibration3_L12.json")
    summ = c3["train_summary"]
    m1k, m2k = [k for k in summ if k.startswith("M1")][0], [k for k in summ if k.startswith("M2")][0]
    S["cal3_m1_acc"], S["cal3_m1_cert"] = 100 * summ[m1k]["accuracy"], 100 * summ[m1k]["certified"]
    S["cal3_m2_acc"], S["cal3_m2_cert"] = 100 * summ[m2k]["accuracy"], 100 * summ[m2k]["certified"]
    S["cal3_adopt"] = c3["adopt_M2"]
    from benchmark_large import parse_formula
    refr, heavy = {"Ti", "V", "Cr", "Zr", "Nb", "Mo", "Hf", "Ta", "W", "Re"}, {"Nb", "Mo", "Ta", "W", "Hf", "Zr"}
    m1rows = [r for r in c3["train_rows"] if r["variant"] == m1k]
    td_err = [r for r in m1rows if not r["match"]
              and not (set(parse_formula(r["name"])) <= refr and set(parse_formula(r["name"])) & heavy)]
    S["cal3_td_err_n"] = len(td_err)
    S["cal3_td_err_twophase"] = sum(r["pred"] == "FCC+BCC" and r["observed"] in ("FCC", "BCC") for r in td_err)
    rs = load("calibration_M1_final_train.json") if os.path.exists(os.path.join(RES, "calibration_M1_final_train.json")) else None
    if rs:
        for l in ("0", "0.5"):
            S[f"rescan_acc_{l}"] = 100 * rs["train_accuracy"][l]
            S[f"rescan_cert_{l}"] = 100 * rs["train_certified"][l]

    # ---- certified solver vs uncertified baselines (baseline_compare.py) ----
    bc = load("baseline_compare.json")
    brows = [r for r in bc["rows"] if "error" not in r]
    S["base_n"] = len(brows)
    S["base_cert_acc"] = 100 * float(np.mean([r["cert_fam"] == r["observed"] for r in brows]))
    for b in ("minlp", "local"):
        h = [r for r in brows if f"{b}_G" in r]
        S[f"base_{b}_n"] = len(h)
        S[f"base_{b}_fail"] = len(brows) - len(h)
        S[f"base_{b}_noneq"] = int(sum(r[f"{b}_G"] > r["cert_G"] + 1e-4 for r in h))
        S[f"base_{b}_below"] = int(sum(r[f"{b}_G"] < r["cert_G"] - 1e-4 for r in h))
        S[f"base_{b}_famdiff"] = int(sum(r[f"{b}_fam"] != r["cert_fam"] for r in h))
        S[f"base_{b}_acc"] = 100 * float(np.mean([r[f"{b}_fam"] == r["observed"] for r in h]))
        S[f"base_{b}_certacc_same"] = 100 * float(np.mean([r["cert_fam"] == r["observed"] for r in h]))
        w = [r for r in h if r[f"{b}_fam"] != r["cert_fam"]]
        S[f"base_{b}_diff_basewin"] = int(sum(r[f"{b}_fam"] == r["observed"] for r in w))
        S[f"base_{b}_diff_certwin"] = int(sum(r["cert_fam"] == r["observed"] for r in w))
        S[f"base_{b}_time"] = float(np.mean([r[f"{b}_time"] for r in h]))
        S[f"base_{b}_missb2"] = int(sum("B2" in r["cert_con"] and "B2" not in r[f"{b}_con"] for r in w))
        S[f"base_{b}_excess_med"] = float(np.median([r[f"{b}_G"] - r["cert_G"] for r in h
                                                      if r[f"{b}_G"] > r["cert_G"] + 1e-4]))
    fails = [r for r in brows if "local_G" not in r]
    S["base_local_failset_certacc"] = 100 * float(np.mean([r["cert_fam"] == r["observed"] for r in fails]))
    S["base_cert_time"] = float(np.mean([r["cert_time"] for r in brows]))

    json.dump(S, open(os.path.join(OUT, "stats.json"), "w"), indent=1, default=float)

    # ---- LaTeX macros ----
    def f1(x): return f"{x:.1f}"
    def f2(x): return f"{x:.2f}"
    def f3(x): return f"{x:.3f}"
    def pv(p): return f"{p:#.2g}" if p >= 0.001 else f"{p:.1e}".replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + "}"
    M = {
        "ConsKnown": f"{S['cons_known_k']}/{S['cons_known_n']}",
        "ConsSearch": f"{S['cons_search_k']}/{S['cons_search_n']}",
        "ConsLarge": f"{S['cons_large_k']:,}/{S['cons_large_n']:,}",
        "ConsLargePct": f1(100 * S['cons_large_k'] / S['cons_large_n']),
        "LargeAlloys": str(S["large_alloys"]),
        "SearchSAC": f"{S['search_sac_k']}/{S['search_runs_each']}",
        "SearchTPE": f"{S['search_tpe_k']}/{S['search_runs_each']}",
        "KnownMatch": f"{S['known_match_k']}/{S['known_n']}",
        "TestN": str(S["test_all_n"]), "TrainN": str(S["train_n"]),
        "TestModel": f1(S["test_all_model"]), "TestModelCI": f"{f1(S['test_all_model_lo'])}--{f1(S['test_all_model_hi'])}",
        "TestVEC": f1(S["test_all_vec"]), "TestVECCI": f"{f1(S['test_all_vec_lo'])}--{f1(S['test_all_vec_hi'])}",
        "TestP": pv(S["test_all_p"]), "TestB": str(S["test_all_b"]), "TestC": str(S["test_all_c"]),
        "RefrN": str(S["test_refr_n"]), "RefrModel": f1(S["test_refr_model"]), "RefrVEC": f1(S["test_refr_vec"]),
        "RefrModelCI": f"{f1(S['test_refr_model_lo'])}--{f1(S['test_refr_model_hi'])}",
        "RefrP": pv(S["test_refr_p_holm"]),
        "TdalN": str(S["test_tdal_n"]), "TdalModel": f1(S["test_tdal_model"]), "TdalVEC": f1(S["test_tdal_vec"]),
        "TdalModelCI": f"{f1(S['test_tdal_model_lo'])}--{f1(S['test_tdal_model_hi'])}",
        "TdalVECCI": f"{f1(S['test_tdal_vec_lo'])}--{f1(S['test_tdal_vec_hi'])}",
        "TdalP": pv(S["test_tdal_p_holm"]),
        "ThetaLam": f"{S['theta_lam']:g}", "ThetaS": f"{S['theta_s']:g}", "ThetaVzero": f"{S['theta_v0']:g}",
        "LavesPos": str(S["laves_n_pos"]), "LavesNeg": str(S["laves_n_neg"]),
        "LavesPairAUC": f2(S["laves_pair_auc"]),
        "LavesPairAUCCI": f"{f2(S['laves_pair_auc_lo'])}--{f2(S['laves_pair_auc_hi'])}",
        "LavesPhysMin": f2(S["laves_phys_auc_min"]), "LavesPhysMax": f2(S["laves_phys_auc_max"]),
        "LavesSens": f2(S["laves_sens"] / 100), "LavesSpec": f2(S["laves_spec"] / 100),
        "LavesTP": str(S["laves_tp"]), "LavesTN": str(S["laves_tn"]),
        "LavesBandN": str(S["laves_band_n"]), "LavesBandPos": str(S["laves_band_pos"]),
        "CalThreeMOneAcc": f1(S["cal3_m1_acc"]), "CalThreeMOneCert": f1(S["cal3_m1_cert"]),
        "CalThreeMTwoAcc": f1(S["cal3_m2_acc"]), "CalThreeMTwoCert": f1(S["cal3_m2_cert"]),
        "CalThreeErrN": str(S["cal3_td_err_n"]), "CalThreeErrTwoPhase": str(S["cal3_td_err_twophase"]),
        "BaseN": str(S["base_n"]), "BaseCertAcc": f1(S["base_cert_acc"]),
        "BaseCertTime": f"{S['base_cert_time']:.0f}",
        "BaseLocalFailSetCertAcc": f1(S["base_local_failset_certacc"]),
    }
    for b, B in (("minlp", "Minlp"), ("local", "Local")):
        M.update({f"Base{B}N": str(S[f"base_{b}_n"]), f"Base{B}Fail": str(S[f"base_{b}_fail"]),
                  f"Base{B}NonEq": str(S[f"base_{b}_noneq"]),
                  f"Base{B}NonEqPct": f"{100 * S[f'base_{b}_noneq'] / S[f'base_{b}_n']:.0f}",
                  f"Base{B}Below": str(S[f"base_{b}_below"]),
                  f"Base{B}FamDiff": str(S[f"base_{b}_famdiff"]),
                  f"Base{B}FamDiffPct": f"{100 * S[f'base_{b}_famdiff'] / S[f'base_{b}_n']:.0f}",
                  f"Base{B}Acc": f1(S[f"base_{b}_acc"]), f"Base{B}CertAccSame": f1(S[f"base_{b}_certacc_same"]),
                  f"Base{B}DiffBaseWin": str(S[f"base_{b}_diff_basewin"]),
                  f"Base{B}DiffCertWin": str(S[f"base_{b}_diff_certwin"]),
                  f"Base{B}Time": f"{S[f'base_{b}_time']:.1f}",
                  f"Base{B}Excess": f2(S[f"base_{b}_excess_med"]), f"Base{B}MissBtwo": str(S[f"base_{b}_missb2"])})
    if "rescan_acc_0" in S:
        M.update({"LamZeroAcc": f1(S["rescan_acc_0"]), "LamZeroCert": f1(S["rescan_cert_0"]),
                  "LamHalfAcc": f1(S["rescan_acc_0.5"]), "LamHalfCert": f1(S["rescan_cert_0.5"])})
    for tag, T in (("free", "Free"), ("lc", "Lc")):
        for m in ("SAC", "TPE"):
            M[f"Disc{T}{m}Med"] = f3(S[f"disc_{tag}_{m}_med"])
            M[f"Disc{T}{m}Range"] = f"{f3(S[f'disc_{tag}_{m}_min'])}--{f3(S[f'disc_{tag}_{m}_max'])}"
            M[f"Disc{T}{m}EtwMed"] = f3(S[f"disc_{tag}_{m}_e20med"])
            M[f"Disc{T}{m}Time"] = f"{S[f'disc_{tag}_{m}_time']:.0f}"
            M[f"Disc{T}{m}Val"] = f"{S[f'disc_{tag}_{m}_val_k']}/{S[f'disc_{tag}_{m}_val_n']}"
        M[f"Disc{T}N"] = str(S[f"disc_{tag}_n"])
        M[f"Disc{T}P"] = pv(S[f"disc_{tag}_p_final"])
        M[f"Disc{T}PEtw"] = pv(S[f"disc_{tag}_p_e20"])
    with open(os.path.join(OUT, "stats.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by compute_stats.py -- do not edit by hand\n")
        for k, v in M.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in M.items():
        print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
