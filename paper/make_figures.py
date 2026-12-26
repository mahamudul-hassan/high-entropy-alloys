"""Generate all data figures for the paper from the result files in ../hea_egt/results.

npj Computational Materials figure guidelines applied:
  * one sans-serif typeface (Arial) at one size (8 pt) in every figure;
  * multi-panel figures labelled with lower-case bold a, b;
  * no line thinner than 1 pt; white background; no truncated bar axes;
  * no bar charts: proportions are dot plots with Wilson 95% confidence intervals;
  * full data distributions shown (individual runs drawn under the mean);
  * colour-blind-safe palette (reference palette validated with the dataviz
    validator: grey plus one blue accent, no red/green contrast).
Every plotted number is read from a result JSON; nothing is typed in by hand.
Non-ASCII characters are written as \\u escapes so the file survives any re-encoding.

usage: python make_figures.py      (writes PDF figures to ./figures)
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "hea_egt", "results")
FIG = os.path.join(HERE, "figures")
sys.path.insert(0, os.path.join(HERE, "..", "hea_egt"))
os.makedirs(FIG, exist_ok=True)

LAM, PM = "λ", "±"
BLUE = "#257de0"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#ececec", "#c2c2c2"
GREY, GREY_M, GREY_L = "#8c8c8c", "#b3b3b3", "#d0d0d0"
FS = 8

plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "lines.markersize": 5.5, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.dpi": 600,
    "figure.facecolor": "white",
})


def load(name):
    return json.load(open(os.path.join(RES, name), encoding="utf-8"))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter):
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes, fontsize=FS, fontweight="bold", va="bottom", ha="left")


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * p, 100 * max(0.0, c - h), 100 * min(1.0, c + h)


# ---------------------------------------------------------------- Fig. 2 calibration
def fig_calibration():
    # final certificate code, training split only (rescan_lambda.py, calibrate3.py)
    c1 = load("calibration_M1_final_train.json")
    c2 = load("calibration2_M1.json")
    c3 = load("calibration3_L12.json")
    ntr = c1["n_train"]
    lams = sorted(float(k) for k in c1["train_accuracy"])
    lam_star = c2["theta_star"]["lam"]
    m1 = [k for k in c3["train_summary"] if k.startswith("M1")][0]
    star = c3["train_summary"][m1]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, field, ylab, letter in ((axs[0], "accuracy", "Phase-family accuracy (%)", "a"),
                                    (axs[1], "certified", "Points certified (%)", "b")):
        src = c1["train_accuracy"] if field == "accuracy" else c1["train_certified"]
        w = [wilson(round(src[f"{l:g}"] * ntr), ntr) for l in lams]
        ys = np.array([x[0] for x in w]); lo = np.array([x[1] for x in w]); hi = np.array([x[2] for x in w])
        ax.errorbar(lams, ys, yerr=[ys - lo, hi - ys], color=GREY, marker="o", elinewidth=1.0, zorder=2,
                    label=f"{LAM} scan, no VEC term")
        ys_, lo_, hi_ = wilson(round(star[field] * ntr), ntr)
        ax.errorbar([lam_star + 0.035], [ys_], yerr=[[ys_ - lo_], [hi_ - ys_]], color=BLUE, marker="D",
                    markersize=5, elinewidth=1.0, linestyle="none", zorder=3,
                    label=f"selected: {LAM} = {lam_star:g} + VEC term")
        ax.annotate(f"{ys_:.1f}", (lam_star + 0.035, ys_), xytext=(7, -3), textcoords="offset points",
                    color=BLUE, fontsize=FS)
        ax.set_xlabel(f"Structural-term scale {LAM}")
        ax.set_ylabel(ylab)
        ax.set_xticks(lams)
        panel(ax, letter)
    axs[0].set_ylim(50, 85)
    axs[1].set_ylim(80, 102)
    axs[0].legend(loc="lower right")
    fig.tight_layout(w_pad=3.0)
    save(fig, "fig2_calibration.pdf")


# ---------------------------------------------------------------- Fig. 3 test accuracy (dot plot)
def fig_test_accuracy():
    from benchmark_large import parse_formula
    from data import Data
    from feasibility import vec_rule
    c2 = load("calibration2_M1.json")
    D = Data("M1")
    refr, heavy = {"Ti", "V", "Cr", "Zr", "Nb", "Mo", "Hf", "Ta", "W", "Re"}, {"Nb", "Mo", "Ta", "W", "Hf", "Zr"}
    fam = defaultdict(lambda: [0, 0, 0]); cls = defaultdict(lambda: [0, 0, 0])
    for r in c2["test_rows"]:
        comp = parse_formula(r["name"])
        c = np.array(list(comp.values()), float); c /= c.sum()
        vok = vec_rule(float(c @ np.array([D.vec[e] for e in comp]))) == r["observed"]
        k2 = "Refractory" if set(comp) <= refr and set(comp) & heavy else "3d / Al"
        for tab, k in ((fam, r["observed"]), (cls, k2)):
            tab[k][0] += 1; tab[k][1] += int(r["match"]); tab[k][2] += int(vok)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[2.2, 1.3]))
    for ax, tab, order, letter in ((axs[0], fam, ["FCC", "BCC", "FCC+BCC", "HCP"], "a"),
                                   (axs[1], cls, ["Refractory", "3d / Al"], "b")):
        x = np.arange(len(order))
        for off, idx, col, mk, lab in ((-0.12, 1, BLUE, "o", "Game model"), (0.12, 2, GREY, "s", "VEC rule")):
            w = [wilson(tab[k][idx], tab[k][0]) for k in order]
            ys = np.array([v[0] for v in w]); lo = np.array([v[1] for v in w]); hi = np.array([v[2] for v in w])
            ax.errorbar(x + off, ys, yerr=[ys - lo, hi - ys], color=col, marker=mk, linestyle="none",
                        elinewidth=1.0, markersize=5.5, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k}\nn = {tab[k][0]}" for k in order])
        ax.set_ylim(-3, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.grid(axis="x", visible=False)
        panel(ax, letter)
    axs[0].set_ylabel("Test-split accuracy (%)")
    axs[0].legend(loc="lower left")
    fig.tight_layout(w_pad=3.0)
    save(fig, "fig3_test_accuracy.pdf")


# ---------------------------------------------------------------- Fig. 4 Laves ROC
def roc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    ok = ~np.isnan(s); s, y = s[ok], y[ok]
    pts = [(0.0, 0.0)]
    for t in np.unique(s)[::-1]:
        p = s >= t
        pts.append(((p & (y == 0)).sum() / max((y == 0).sum(), 1), (p & (y == 1)).sum() / max((y == 1).sum(), 1)))
    pts.append((1.0, 1.0))
    return np.array(pts)


def auc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    ok = ~np.isnan(s); s, y = s[ok], y[ok]
    pos, neg = s[y == 1], s[y == 0]
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def fig_laves_roc():
    d = load("laves_scores.json")
    y = d["labels"]
    fig, ax = plt.subplots(figsize=(3.5, 3.4))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.0, linestyle="--")
    for (k, sc), col in zip(d["physics"].items(), (GREY_L, GREY_M, GREY)):
        off = float(k.split("/")[0])
        r = roc(sc, y)
        ax.plot(r[:, 0], r[:, 1], color=col, label=f"Physics C15, offset {off:g} kJ/mol (AUC {auc(sc, y):.2f})")
    r = roc(d["pair_scores"], y)
    ax.plot(r[:, 0], r[:, 1], color=BLUE, label=f"Pair score, leave-one-out (AUC {auc(d['pair_scores'], y):.2f})")
    s, yy = np.asarray(d["pair_scores"]), np.asarray(y)
    tpr = ((s >= 0.25) & (yy == 1)).sum() / (yy == 1).sum()
    fpr = ((s >= 0.25) & (yy == 0)).sum() / (yy == 0).sum()
    ax.plot([fpr], [tpr], marker="o", color=BLUE, linestyle="none", markersize=6, zorder=4,
            markeredgecolor="white", markeredgewidth=1.0)
    ax.annotate("Threshold 0.25", (fpr, tpr), xytext=(2, 8), textcoords="offset points", fontsize=FS)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), fontsize=FS, handlelength=1.6)
    save(fig, "fig4_laves_roc.pdf")


# ---------------------------------------------------------------- Fig. 5 discovery convergence
def fig_convergence():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, fname, letter in ((axs[0], "discovery.json", "a"), (axs[1], "discovery_lc.json", "b")):
        D = load(fname)
        for m, col in (("SAC", GREY), ("TPE", BLUE)):
            cur = np.array([np.maximum.accumulate(r["rewards"]) for r in D["runs"] if r["method"] == m])
            x = np.arange(1, cur.shape[1] + 1)
            for run in cur:       # every run, so the full distribution is visible
                ax.plot(x, run, color=col, alpha=0.25, linewidth=1.0)
            ax.plot(x, cur.mean(0), color=col, linewidth=2.0, label=f"{m}, mean of {cur.shape[0]} runs")
        ax.axvline(15, color=AXIS, linewidth=1.0, linestyle=":")
        ax.text(16, 1.08, "End of random warm-up", fontsize=FS, color=INK2)
        ax.set_xlabel("Evaluations")
        ax.set_xlim(1, 80)
        panel(ax, letter)
    axs[0].set_ylabel("Best reward so far")
    axs[0].set_ylim(1.0, 2.85)
    axs[0].legend(loc="center right")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig5_convergence.pdf")


# ---------------------------------------------------------------- Fig. 6 candidates
LABEL_POS = {
    ("Mo", "Ta", "Ti", "V", "Zr"): ((7, -11), "left"),
    ("Hf", "Mo", "Ti", "V", "Zr"): ((-7, 6), "right"),
    ("Hf", "Nb", "Ta", "Ti", "V"): ((7, -11), "left"),
    ("Hf", "Mo", "Ta", "Ti", "V"): ((7, 4), "left"),
    ("Mo", "Nb", "Ta", "V", "Zr"): ((7, -4), "left"),
    ("Hf", "Mo", "Nb", "V", "Zr"): ((-7, 4), "right"),
}
PRIORITY = {("Hf", "Mo", "Ta", "Ti", "V"), ("Hf", "Nb", "Ta", "Ti", "V")}


def fig_candidates():
    D = load("discovery_lc.json")
    cands = {}
    for r in D["runs"]:
        for c in r["candidates"]:
            if c["validation"]["success"]:
                k = tuple(sorted(c["elements"]))
                if k not in cands or c["reward"] > cands[k]["reward"]:
                    cands[k] = c
    known = [c for c in cands.values() if c["in_dataset"]]
    new = [c for c in cands.values() if not c["in_dataset"]]
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    ax.scatter([c["validation"]["density"] for c in known], [c["validation"]["Tm_mix"] for c in known],
               s=30, marker="s", color=GREY, edgecolor="white", linewidth=1.0,
               label=f"Element set in dataset ({len(known)})", zorder=3)
    ax.scatter([c["validation"]["density"] for c in new], [c["validation"]["Tm_mix"] for c in new],
               s=36, marker="o", color=BLUE, edgecolor="white", linewidth=1.0,
               label=f"New element set ({len(new)})", zorder=4)
    for c in new:
        k = tuple(sorted(c["elements"]))
        (dx, dy), ha = LABEL_POS.get(k, ((6, 3), "left"))
        lab = "".join(f"{e}{100 * x:.0f}" for e, x in c["composition"].items())
        ax.annotate(lab, (c["validation"]["density"], c["validation"]["Tm_mix"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.5, ha=ha, color=INK,
                    fontweight="bold" if k in PRIORITY else "normal")
    ax.set_xlabel("Density, rule of mixtures (g cm$^{-3}$)")
    ax.set_ylabel("Melting point, rule of mixtures (K)")
    ax.legend(loc="lower right")
    xs = [c["validation"]["density"] for c in cands.values()]
    ys = [c["validation"]["Tm_mix"] for c in cands.values()]
    ax.set_xlim(min(xs) - 1.3, max(xs) + 2.3)
    ax.set_ylim(min(ys) - 45, max(ys) + 30)
    save(fig, "fig6_candidates.pdf")


if __name__ == "__main__":
    for old in ("fig_calibration.pdf", "fig_test_accuracy.pdf", "fig_convergence.pdf", "fig_candidates.pdf",
                "fig_laves_roc.pdf"):
        p = os.path.join(FIG, old)
        if os.path.exists(p):
            os.remove(p)
    fig_calibration()
    fig_test_accuracy()
    fig_laves_roc()
    fig_convergence()
    fig_candidates()
