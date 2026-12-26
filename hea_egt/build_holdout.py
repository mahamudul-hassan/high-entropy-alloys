"""Merge the hold-out candidate files into one table with a reliability tier.

Inputs (kept unchanged):
  external_data/new_holdout_candidates.csv  (batch 1, curated by Claude; PDFs checked where marked)
  external_data/new_holdout_batch2.csv      (batch 2, extracted by a sub-agent; 137/146 quotes verified verbatim)
Output:
  external_data/new_holdout_all.csv

Tier rules (fixed BEFORE any model is evaluated on these data):
  OUT      label is OUT_OF_SCOPE / contains L12-only or an intermetallic, or the composition contains O
  EXCLUDE  the phase result is driven by something the model does not describe: oxygen contamination,
           elemental-powder HPT blends, incipient melting, flagged EXCLUDE
  B        usable but caveated: powder / AM / coating / cold-rolled / weld, phases possibly formed on
           quench, ambiguous, preprint, implausible data, low temperature (< 0.5 Tm) or very short (< 1 h)
  A        bulk alloy, explicit anneal T, phases stated, no caveat
"""
import csv
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(HERE, "external_data")

B_WORDS = ("powder", "coating", "cold-rolled", "cold rolled", "rolled", "weld", "quench", "ambiguous", "preprint",
           "implausible", "low temperature", "low t", "kinetic", "additive", "atomis", "atomiz", "milled",
           "spark plasma", "sps", "in-situ", "htxrd", "inferred", "inference", "deformed", "oxidation", "si;")
EXCL_WORDS = ("oxygen contamination", "exclude?", "remelted", "elemental blend", "not a homogeneous solid",
              "intentionally o-doped")


def tier(label, flags, formula, time_h):
    f = flags.lower()
    if label in ("OUT_OF_SCOPE", "FCC+L12") or re.search(r"(?<![A-Za-z])O(?![a-z])", formula.replace("Co", "")):
        return "OUT"
    if any(w in f for w in EXCL_WORDS):
        return "EXCLUDE"
    try:
        short = float(time_h) < 1.0
    except ValueError:
        short = False
    if short or any(w in f for w in B_WORDS):
        return "B"
    return "A"


def main():
    out = []
    for r in csv.DictReader(open(os.path.join(EXT, "new_holdout_candidates.csv"), encoding="utf-8")):
        out.append(dict(formula=r["formula"], label=r["label"], phases=r["phases_abstract"], T_K=r["anneal_T_K"],
                        time_h=r["anneal_time_h"], processing=r["processing"], flags=r["flags"],
                        in_MPEA_as=r["in_MPEA_as"], source=f"{r['first_author']} {r['year']}", link=r["link"],
                        evidence=r.get("pdf_evidence", ""), pdf_checked=r.get("pdf_checked_by_claude", ""),
                        batch="1"))
    for r in csv.DictReader(open(os.path.join(EXT, "new_holdout_batch2.csv"), encoding="utf-8")):
        out.append(dict(formula=r["formula"], label=r["label"], phases=r["phases_reported"], T_K=r["anneal_T_K"],
                        time_h=r["anneal_time_h"], processing=r["processing"],
                        flags="; ".join(x for x in (r["flags"], r["cooling"]) if x),
                        in_MPEA_as=r["in_MPEA_as"], source=f"{r['first_author']} {r['year']}", link=r["doi"],
                        evidence=r["evidence"], pdf_checked="yes (sub-agent; quote check)", batch="2"))
    for r in out:
        r["tier"] = tier(r["label"], r["flags"], r["formula"], r["time_h"])
    fields = ["tier", "formula", "label", "phases", "T_K", "time_h", "processing", "flags", "in_MPEA_as", "source",
              "link", "evidence", "pdf_checked", "batch"]
    with open(os.path.join(EXT, "new_holdout_all.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(out, key=lambda r: ("A B EXCLUDE OUT".split().index(r["tier"]), r["source"], r["formula"])))
    for t in ("A", "B", "EXCLUDE", "OUT"):
        rr = [r for r in out if r["tier"] == t]
        new = {r["formula"] for r in rr if not r["in_MPEA_as"]}
        print(f"tier {t:8s}: {len(rr):3d} rows, {len(new):3d} distinct compositions not in MPEA")
    ab = [r for r in out if r["tier"] in ("A", "B")]
    print(f"A+B: {len(ab)} rows, {len({r['formula'] for r in ab if not r['in_MPEA_as']})} new compositions; "
          f"labels {dict((l, sum(r['label'] == l for r in ab)) for l in sorted({r['label'] for r in ab}))}")


if __name__ == "__main__":
    main()
