"""Generate the LaTeX tables of the paper from ../hea_egt/results (no hand-typed numbers).

Writes generated/table_known.tex, generated/table_candidates.tex.
"""
import itertools
import json
import os
import sys
from collections import defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "hea_egt", "results")
OUT = os.path.join(HERE, "generated")
sys.path.insert(0, os.path.join(HERE, "..", "hea_egt"))
os.makedirs(OUT, exist_ok=True)
VARIANT = "M1@0.5@-2000@7.4"


def load(name):
    return json.load(open(os.path.join(RES, name), encoding="utf-8"))


def chem(name):
    """CoCrFeMnNi -> CoCrFeMnNi, Al0.3CoCrFeNi -> Al$_{0.3}$CoCrFeNi."""
    import re
    return re.sub(r"(\d+(?:\.\d+)?)", r"$_{\1}$", name)


def phase(s):
    return s.replace("+", " + ")


def table_known():
    known = load(f"known_check_{VARIANT}.json")
    lines = []
    for k in known:
        preds = [r["predicted"] for r in k["scan"]]
        uniq = []
        for p in preds:
            if p not in uniq:
                uniq.append(p)
        model = phase(uniq[0]) + " at all $T$" if len(uniq) == 1 else ", ".join(phase(u) for u in uniq)
        agree = "Yes" if k["model_match_any"] else "No"
        cons = f"{k['n_consistent']}/{k['n_T']}"
        lines.append(f"{chem(k['alloy'])} & {phase(k['observed'])} & {model} & {cons} & {agree} \\\\")
    body = "\n".join(lines)
    tex = (r"""\begin{table}[p]
\centering
\caption{\textbf{Ten development alloys at their reported compositions.} The model equilibrium was computed at nine
temperatures between 0.55 and 0.95 of the rule-of-mixtures melting point $T_\mathrm{m}$. ``Consistent'' counts
temperatures at which the MINLP solution is certified and its Gibbs energy is not above that of any of 20
replicator end states. ``Agrees'' means the observed phase family is reproduced at some temperature in the range.}
\label{tab:known}
\small
\begin{tabular}{lllcc}
\toprule
Alloy & Observed & Model, $0.55$--$0.95\,T_\mathrm{m}$ & Consistent & Agrees \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    open(os.path.join(OUT, "table_known.tex"), "w", encoding="utf-8").write(tex)


def table_candidates():
    from benchmark_large import parse_formula
    D = load("discovery_lc.json")
    df = pd.read_csv(os.path.join(HERE, "..", "hea_egt", "external_data", "MPEA_dataset.csv"))
    pair = defaultdict(lambda: [0, 0])
    for f, ms in zip(df["FORMULA"], df["PROPERTY: Microstructure"]):
        for a, b in itertools.combinations(sorted(parse_formula(f)), 2):
            pair[(a, b)][1] += 1; pair[(a, b)][0] += int("Laves" in str(ms))
    cands = {}
    for r in D["runs"]:
        for c in r["candidates"]:
            if c["validation"]["success"] and not c["in_dataset"]:
                k = tuple(sorted(c["elements"]))
                if k not in cands or c["reward"] > cands[k]["reward"]:
                    cands[k] = c
    rows = []
    for c in sorted(cands.values(), key=lambda c: c["validation"]["density"]):
        v = c["validation"]
        comp = "".join(f"{e}$_{{{100 * x:.0f}}}$" for e, x in c["composition"].items())
        best, bp = 0.0, "--"
        for a, b in itertools.combinations(sorted(c["elements"]), 2):
            l, n = pair.get((a, b), (0, 0))
            if n >= 3 and l / n > best:
                best, bp = l / n, f"{a}--{b}"
        m = "/".join(f"{row['margin']:+.2f}" for row in v["rows"])
        rows.append(f"{comp} & {v['density']:.2f} & {v['Tm_mix']:,.0f} & {v['VEC']:.2f} & {v['delta']:.2f} & "
                    f"{m} & {bp} ({100 * best:.0f}\\%) \\\\")
    tex = (r"""\begin{table}[p]
\centering
\caption{\textbf{New single-BCC candidates from the Laves-constrained discovery search.} All are certified at
$0.6$ and $0.9\,T_\mathrm{m}$, reach BCC from 20 of 20 replicator starts, satisfy $\Omega\ge1.1$ and
$\delta\le6.6\%$, and are BCC by the VEC rule. Density and $T_\mathrm{m}$ are rule-of-mixtures estimates. Margins
are invasion margins in units of $RT$. The last column gives the element pair with the largest fraction of
Laves-containing alloys in the MPEA dataset.}
\label{tab:candidates}
\small
\begin{tabular}{lcccccc}
\toprule
Composition (at.\%) & $\rho$ (g\,cm$^{-3}$) & $T_\mathrm{m}$ (K) & VEC & $\delta$ (\%) & Margin $0.6/0.9\,T_\mathrm{m}$ & Highest-risk pair \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    open(os.path.join(OUT, "table_candidates.tex"), "w", encoding="utf-8").write(tex)


if __name__ == "__main__":
    table_known()
    table_candidates()
    print("wrote generated/table_known.tex, generated/table_candidates.tex")
