"""Direct CALPHAD baseline: full MatCalc open-database equilibrium (pycalphad) for the 3d/Al TRAINING alloys
at the model's evaluation temperature (0.85 Tm). Purpose: measure what these databases can achieve at best,
before building them into the payoff. Both databases (mc_fe, mc_ni) are reported; there is no selection.
Scores: 'strict' (any intermetallic > 2 % makes the prediction out of family = wrong) and 'ss' (intermetallics
ignored, family from solid-solution phases only). Progress every 5 alloys; resumable via .jsonl."""
import json, os, sys, time, warnings
from multiprocessing import Pool
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
DBS = {"mc_fe": "mc_fe_v2062.tdb", "mc_ni": "mc_ni_v2036.tdb"}
FCC = {"FCC_A1", "GAMMA_PRIME", "PDFE_L12"}
BCC = {"BCC_A2", "BCC_B2", "NIAL", "BCC_DISL", "H_BCC"}
_DB = {}


def fam_of(phases, ss_only):
    from benchmark_large import family
    lab = set()
    for p in phases:
        b = p.split("#")[0]
        lab.add("FCC" if b in FCC else "BCC" if b in BCC else "HCP" if b == "HCP_A3" else "LIQ" if b == "LIQUID"
                else None if ss_only else "Other")
    lab.discard(None)
    return family("+".join(sorted(lab))) if lab else None


def run(args):
    case, dbk, T = args
    from pycalphad import Database, equilibrium, variables as v
    from pycalphad.core.utils import filter_phases
    from tdb_loader import clean
    if dbk not in _DB:
        _DB[dbk] = Database(clean(os.path.join(HERE, "external_data", "tdb", DBS[dbk])))
    db = _DB[dbk]
    els = [e.upper() for e in case["comp"]]
    comps = els + ["VA"]
    phases = [p for p in filter_phases(db, comps) if not p.endswith("_GAS")]
    tot = sum(case["comp"].values())
    x = {e.upper(): case["comp"][e] / tot for e in case["comp"]}
    cond = {v.T: T, v.P: 101325, v.N: 1}
    for e in sorted(els)[1:]:
        cond[v.X(e)] = x[e]
    t0 = time.time()
    try:
        eq = equilibrium(db, comps, phases, cond, calc_opts={"pdens": 200})
        ph = eq.Phase.values.squeeze(); npf = eq.NP.values.squeeze()
        res = {}
        for p, f in zip(ph, npf):
            if p and not np.isnan(f):
                res[str(p)] = res.get(str(p), 0) + float(f)
        keep = [p for p, f in res.items() if f > 0.02]
        out = dict(phases=res, strict=fam_of(keep, False), ss=fam_of(keep, True))
    except Exception as ex:
        out = dict(phases={}, strict=None, ss=None, error=f"{type(ex).__name__}: {ex}"[:200])
    out.update(name=case["name"], db=dbk, T=T, observed=case["observed"], seconds=time.time() - t0)
    out["match_strict"] = out["strict"] == case["observed"]
    out["match_ss"] = out["ss"] == case["observed"]
    return out


def main():
    from benchmark_large import build_cases, IN_SAMPLE
    from calibrate import split
    from calibrate4 import cls
    from data import Data
    D = Data("M1")
    cases, _ = build_cases(D)
    train, _ = split([c for c in cases if c["canon"] not in IN_SAMPLE])
    train = [c for c in train if cls(c["comp"]) == "3d/Al"]
    if len(sys.argv) > 1:
        train = train[:int(sys.argv[1])]
    tasks = []
    for c in train:
        tm = sum(D.tm[e] * a for e, a in c["comp"].items()) / sum(c["comp"].values())
        for k in DBS:
            tasks.append((c, k, 0.85 * tm))
    part = os.path.join(OUT, "calphad_baseline_partial.jsonl")
    rows = [json.loads(l) for l in open(part)] if os.path.exists(part) else []
    done = {(r["name"], r["db"]) for r in rows}
    todo = [t for t in tasks if (t[0]["name"], t[1]) not in done]
    print(f"{len(train)} 3d/Al training alloys; resumed {len(rows)}, {len(todo)} to go", flush=True)
    t0 = time.time()
    with Pool(4) as pool, open(part, "a") as fp:
        for k, r in enumerate(pool.imap(run, todo, chunksize=1), 1):
            rows.append(r); fp.write(json.dumps(r) + "\n"); fp.flush()
            if k % 10 == 0 or k == len(todo):
                s = []
                for d in DBS:
                    rr = [x for x in rows if x["db"] == d]
                    s.append(f"{d}: strict {np.mean([x['match_strict'] for x in rr]):.3f} "
                             f"ss {np.mean([x['match_ss'] for x in rr]):.3f} (n={len(rr)}, err={sum('error' in x for x in rr)})")
                print(f"[{time.time()-t0:5.0f}s] {len(rows)}/{len(tasks)} | " + " | ".join(s), flush=True)
    json.dump(rows, open(os.path.join(OUT, "calphad_baseline.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
