"""Phase-specific binary interaction parameters from the MatCalc open CALPHAD databases (model M3).

Source: MatCalc open databases (ODbL), TU Wien, E. Povoden-Karadeniz:
mc_ni v2.036, mc_fe v2.062, mc_al v2.037, in external_data/tdb/.

What is extracted (pre-registered, see M3_PROTOCOL.md):
  * L0(T) for FCC_A1, BCC_A2, HCP_A3 and LIQUID, for binary substitutional pairs (interstitial
    sublattice = VA). Higher-order RK terms (L1, L2, ...) and ternary terms are NOT used, so
    G_ex = sum_{i<j} x_i x_j L0_ij(T): this is exactly the regular-solution form of the existing
    model (W_ij <-> L0_ij), and it is exact at the equiatomic binary point.
    Database priority when a pair occurs in several files: mc_ni > mc_fe > mc_al.
  * B2 ordering energy E_AB(T) = G(fully ordered AB, x=1/2) - G(pure BCC A and B, 1/2 each)
    (excess part only; ideal entropy is zero for full order):
      - mc_fe BCC_B2 (split model): E = 0.25*L0_A2(A,B) + 0.5*g,  g = mean(G(A:B), G(B:A)).
        Interaction terms of the ordered part (L(BCC_B2, A,B:B) ...) are ignored.
      - Al-Co only (missing from mc_fe BCC_B2): mc_ni NIAL phase,
        E = G(NIAL, AL:CO:VA) - 0.5*(G(BCC_A2, AL:VA) + G(BCC_A2, CO:VA)).
    In the Bragg-Williams model of thermo.py the fully ordered excess is (Wd + Wo)/4, so
    Wo = 4E - Wd.
Values are tabulated on a temperature grid (cache JSON) so worker processes need no pycalphad.

usage: python calphad_params.py      # (re)build external_data/tdb/calphad_cache.json
"""
import io
import contextlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TDB_DIR = os.path.join(HERE, "external_data", "tdb")
CACHE = os.path.join(TDB_DIR, "calphad_cache.json")
FILES = ("mc_ni_v2036.tdb", "mc_fe_v2062.tdb", "mc_al_v2037.tdb")      # priority order
PHASE_MAP = {"FCC": "FCC_A1", "BCC": "BCC_A2", "HCP": "HCP_A3", "LIQ": "LIQUID"}
TGRID = np.arange(300.0, 4001.0, 5.0)


def _load(f):
    from pycalphad import Database
    from tdb_loader import clean
    with contextlib.redirect_stderr(io.StringIO()):
        return Database(clean(os.path.join(TDB_DIR, f)))


_FUNC_CACHE = {}


def _eval_str(db, s, stack=()):
    """Evaluate an expression string on TGRID; FUNCTION symbols are evaluated (memoised) first."""
    import sympy
    T = sympy.Symbol("T")
    expr = sympy.sympify(s, locals={"T": T})
    deps = sorted((x for x in expr.free_symbols if x.name != "T"), key=lambda x: x.name)
    vals = []
    for d in deps:
        key = (id(db), d.name)
        if key not in _FUNC_CACHE:
            if d.name not in db.symbols or d.name in stack:
                raise ValueError(f"unresolved symbol {d.name}")
            _FUNC_CACHE[key] = _eval_str(db, str(db.symbols[d.name]), stack + (d.name,))
        vals.append(_FUNC_CACHE[key])
    f = sympy.lambdify([T] + deps, expr, "numpy")
    return np.asarray(f(TGRID, *vals), float) * np.ones_like(TGRID)


def _numeric(db, expr):
    """Evaluate a parameter expression (FUNCTIONs resolved) on TGRID."""
    return _eval_str(db, str(expr))


def _name(sp):
    return str(getattr(sp, "name", sp)).upper()


def _binary_L0(db, phase):
    """{(A,B): expr} for L0 (or 'G' written with two constituents, as MatCalc sometimes does)."""
    out = {}
    for p in db._parameters.all():
        if p["phase_name"] != phase or p["parameter_order"] != 0 or p["parameter_type"] not in ("L", "G"):
            continue
        ca = p["constituent_array"]
        if len(ca[0]) != 2:
            continue
        if any(not (len(s) == 1 and _name(list(s)[0]) == "VA") for s in ca[1:]):
            continue
        a, b = sorted(_name(s) for s in ca[0])
        if "VA" in (a, b) or "*" in (a, b):
            continue
        out[(a, b)] = p["parameter"]
    return out


def _endmember(db, phase, cons):
    """G expression of an endmember with constituent tuple `cons` (one species per sublattice)."""
    for p in db._parameters.all():
        if p["phase_name"] != phase or p["parameter_type"] != "G" or p["parameter_order"] != 0:
            continue
        ca = p["constituent_array"]
        if len(ca) == len(cons) and all(len(s) == 1 and _name(list(s)[0]) == c for s, c in zip(ca, cons)):
            return p["parameter"]
    return None


def build_cache():
    dbs = {f: _load(f) for f in FILES}
    L0 = {}                      # "FCC|AL|NI" -> {"src": file, "v": [...]}
    for b, ph in PHASE_MAP.items():
        for f in FILES:
            db = dbs[f]
            if ph not in db.phases:
                continue
            for (a, c), expr in _binary_L0(db, ph).items():
                key = f"{b}|{a}|{c}"
                if key in L0:
                    continue    # higher-priority file already supplied it
                try:
                    L0[key] = {"src": f, "v": _numeric(db, expr).round(3).tolist()}
                except Exception as e:
                    print("skip", key, f, e)
    # ---- B2 ordering energies
    B2 = {}
    fe = dbs["mc_fe_v2062.tdb"]
    a2 = _binary_L0(fe, "BCC_A2")
    seen = set()
    for p in fe._parameters.all():
        if p["phase_name"] != "BCC_B2" or p["parameter_type"] != "G":
            continue
        ca = p["constituent_array"]
        if len(ca) != 3 or any(len(s) != 1 for s in ca):
            continue
        a, c = _name(list(ca[0])[0]), _name(list(ca[1])[0])
        if a == c or (min(a, c), max(a, c)) in seen:
            continue
        pair = (min(a, c), max(a, c))
        seen.add(pair)
        g1 = _endmember(fe, "BCC_B2", (a, c, "VA"))
        g2 = _endmember(fe, "BCC_B2", (c, a, "VA"))
        g = 0.5 * (_numeric(fe, g1) + _numeric(fe, g2 if g2 is not None else g1))
        l0 = _numeric(fe, a2[pair]) if pair in a2 else np.zeros_like(TGRID)
        B2[f"{pair[0]}|{pair[1]}"] = {"src": "mc_fe_v2062.tdb BCC_B2", "v": (0.25 * l0 + 0.5 * g).round(3).tolist()}
    ni = dbs["mc_ni_v2036.tdb"]
    gab = _endmember(ni, "NIAL", ("AL", "CO", "VA"))
    ga, gc = _endmember(ni, "BCC_A2", ("AL", "VA")), _endmember(ni, "BCC_A2", ("CO", "VA"))
    if "AL|CO" not in B2:
        B2["AL|CO"] = {"src": "mc_ni_v2036.tdb NIAL",
                       "v": (_numeric(ni, gab) - 0.5 * (_numeric(ni, ga) + _numeric(ni, gc))).round(3).tolist()}
    json.dump({"T": TGRID.tolist(), "L0": L0, "B2": B2,
               "note": "MatCalc open databases (ODbL); see calphad_params.py docstring"},
              open(CACHE, "w"))
    print(f"wrote {CACHE}: {len(L0)} L0 entries, {len(B2)} B2 entries")


class CalphadData:
    """Lookup of tabulated L0(T) and B2 ordering energies (J/mol)."""

    def __init__(self, path=CACHE):
        d = json.load(open(path))
        self.T = np.array(d["T"])
        self.L0 = {k: np.array(v["v"]) for k, v in d["L0"].items()}
        self.B2 = {k: np.array(v["v"]) for k, v in d["B2"].items()}
        self.src = {k: v["src"] for k, v in d["L0"].items()}

    def _get(self, table, key, T):
        v = table.get(key)
        return None if v is None else float(np.interp(T, self.T, v))

    def l0(self, phase_base, a, b, T):
        a, b = sorted((a.upper(), b.upper()))
        return self._get(self.L0, f"{phase_base}|{a}|{b}", T)

    def b2(self, a, b, T):
        a, b = sorted((a.upper(), b.upper()))
        return self._get(self.B2, f"{a}|{b}", T)


if __name__ == "__main__":
    build_cache()
