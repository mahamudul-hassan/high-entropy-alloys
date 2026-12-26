"""Rebuild refs.bib with Crossref-verified metadata (authors, volume, pages, year, DOI).

Sources, in order: manual overrides below (each checked against Crossref or the publisher record),
then crossref_matches.json entries with title similarity >= 0.95. Journal abbreviations and titles are
kept from the existing refs.bib. Entries not covered keep their existing fields; they are listed at the end.
"""
import json
import re
import shutil

from crossref_lookup import entries

OVERRIDE = {   # targeted Crossref queries (journal-article filter) or DOI look-ups, 2026-12-14
    "ZhangY2013": dict(doi="10.1016/j.pmatsci.2013.10.001", volume="61", pages="1--93", year="2014",
                       authors=["Zhang, Y.", "Zuo, T. T.", "Tang, Z.", "Gao, M. C.", "Dahmen, K. A.", "Liaw, P. K.",
                                "Lu, Z. P."]),
    "Paramore2025": dict(doi="10.1016/j.actamat.2025.120820", volume="289", pages="120820", year="2025"),
    "Sulley2024": dict(doi="10.1016/j.scriptamat.2024.116180", volume="249", pages="116180", year="2024"),
    "YangS2020": dict(doi="10.1016/j.actamat.2020.03.039", volume="192", pages="11--19", year="2020"),
    "ZhuS2025": dict(doi="10.1016/j.actamat.2025.120747", volume="286", pages="120747", year="2025"),
    "Muller2020": dict(doi="10.1016/j.jallcom.2020.155726", volume="842", pages="155726", year="2020"),
    "Bocklund2019": dict(doi="10.1557/mrc.2019.59", volume="9", pages="618--627", year="2019"),
    "Akiba2019": dict(doi="10.1145/3292500.3330701", pages="2623--2631", year="2019"),
    "Haarnoja2018": dict(pages="1861--1870", year="2018", series="Proc. Mach. Learn. Res.", volume="80"),
    "Bergstra2011": dict(pages="2546--2554", year="2011"),
    "Holm1979": dict(),                          # not in Crossref (JSTOR); Scand. J. Stat. 6, 65-70 kept
    "Siddique2026": dict(doi="10.1080/00207543.2026.2762315", year="2026"),
}
KEEP_AUTHORS = {"Siddique2026", "Haarnoja2018", "Bergstra2011", "Holm1979", "Dinsdale1991", "deBoer1988",
                "Sandholm2010", "Wilson1927", "McNemar1947", "Mann1947"}


def initials(given):
    parts = re.split(r"[\s.]+", (given or "").strip())
    out = []
    for p in parts:
        if not p:
            continue
        out.append("-".join(q[0] + "." for q in p.split("-") if q))
    return " ".join(out)


def fmt_authors(lst):
    return " and ".join(f"{fam}, {initials(giv)}".strip().rstrip(",") if giv else fam for fam, giv in lst)


def main():
    shutil.copy("refs.bib", "refs_before_crossref.bib")
    cr = json.load(open("crossref_matches.json", encoding="utf-8"))
    src = open("refs.bib", encoding="utf-8").read()
    out = ["% References for 'Elements as players' (npj Computational Materials submission).\n"
           "% Sources were identified through Consensus and the literature; authors, volume, pages, year and DOI\n"
           "% were completed and checked against Crossref on 2026-12-14 (rebuild_bib.py, crossref_matches.json).\n"
           "% Journal names are abbreviated (Nature style); URLs are not used.\n"]
    unresolved = []
    for e in entries():
        k, t = e["key"], e["type"]
        f = {x: e[x] for x in e if x not in ("type", "key")}
        m = cr.get(k, {})
        ov = OVERRIDE.get(k)
        if ov is not None:
            for x in ("doi", "volume", "pages", "year", "series"):
                if x in ov:
                    f[x] = ov[x]
            if "authors" in ov:
                f["author"] = " and ".join(ov["authors"])
        elif m.get("similarity", 0) >= 0.95 and t == "article":
            f["doi"] = m["doi"]
            if m.get("volume"):
                f["volume"] = m["volume"]
            if m.get("page"):
                f["pages"] = m["page"].replace("-", "--")
            if m.get("year"):
                f["year"] = str(m["year"])
            if m.get("authors") and k not in KEEP_AUTHORS:
                f["author"] = fmt_authors(m["authors"])
        elif t == "article" and "volume" not in f:
            unresolved.append(k)
        f.pop("url", None)
        order = ["author", "title", "journal", "booktitle", "series", "publisher", "address", "volume", "pages",
                 "year", "doi"]
        body = ",\n".join(f"  {x} = {{{f[x]}}}" for x in order if x in f)
        out.append(f"@{t}{{{k},\n{body}}}\n")
    open("refs.bib", "w", encoding="utf-8").write("\n".join(out))
    print("rebuilt refs.bib; unresolved:", unresolved)


if __name__ == "__main__":
    main()
