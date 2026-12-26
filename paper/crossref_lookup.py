"""Look up bibliographic metadata on Crossref for every entry of refs.bib, by title (+ first author).
Writes crossref_matches.json with the best match and a title-similarity score for manual review.
Only public bibliographic data (title, first-author surname) is sent."""
import difflib
import json
import re
import time
import urllib.parse
import urllib.request

UA = "hea-refcheck/1.0 (bibliography completion script)"


def entries(path="refs.bib"):
    b = open(path, encoding="utf-8").read()
    out = []
    for part in re.split(r"\n(?=@)", b):
        m = re.match(r"@(\w+)\{([^,]+),", part)
        if not m:
            continue
        f = dict(re.findall(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", part))
        out.append(dict(type=m.group(1), key=m.group(2), **f))
    return out


def norm(s):
    s = re.sub(r"[{}\\]", "", s or "").lower()
    return re.sub(r"[^a-z0-9 ]", " ", s).split()


def sim(a, b):
    return difflib.SequenceMatcher(None, " ".join(norm(a)), " ".join(norm(b))).ratio()


def query(title, author):
    q = urllib.parse.urlencode({"query.bibliographic": title, "query.author": author, "rows": 5,
                                "select": "DOI,title,author,volume,page,article-number,issued,container-title,"
                                          "short-container-title,type"})
    req = urllib.request.Request("https://api.crossref.org/works?" + q, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["message"]["items"]


def main():
    res = {}
    for e in entries():
        if e["type"] not in ("article", "inproceedings"):
            continue
        title = re.sub(r"[{}]", "", e.get("title", ""))
        first = re.split(r",| and ", e.get("author", ""))[0].strip()
        try:
            items = query(title, first)
        except Exception as ex:
            res[e["key"]] = dict(error=str(ex)); continue
        best = max(items, key=lambda it: sim(title, (it.get("title") or [""])[0]), default=None)
        if best is None:
            res[e["key"]] = dict(error="no result"); continue
        res[e["key"]] = dict(
            bib_title=title, bib_year=e.get("year"), bib_journal=e.get("journal"),
            cr_title=(best.get("title") or [""])[0], similarity=round(sim(title, (best.get("title") or [""])[0]), 3),
            doi=best.get("DOI"), volume=best.get("volume"), page=best.get("page") or best.get("article-number"),
            year=(best.get("issued", {}).get("date-parts") or [[None]])[0][0],
            journal=(best.get("container-title") or [""])[0],
            authors=[(a.get("family"), a.get("given")) for a in best.get("author", [])],
            type=best.get("type"))
        time.sleep(0.5)
    json.dump(res, open("crossref_matches.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for k, v in res.items():
        if "error" in v:
            print(f"{k:22s} ERROR {v['error']}")
        else:
            print(f"{k:22s} sim={v['similarity']:.2f} {v['year']} vol={v['volume']} p={v['page']} doi={v['doi']}")


if __name__ == "__main__":
    main()
