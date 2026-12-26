"""Magnetic Gibbs energy (Inden-Hillert-Jarl model, as in SGTE/CALPHAD) for the HEA game payoff.

G_mag / RT = ln(beta + 1) * f(tau),   tau = T / Tc
Tc(y) = sum_i y_i TC_i and beta(y) = sum_i y_i B_i (linear mixing; no magnetic interaction parameters).
A negative mixed value means antiferromagnetic order; it is divided by the AFM factor
(-1 for BCC, -3 for FCC/HCP), as in Thermo-Calc / pycalphad.

Pure-element TC, BMAGN, AFM factor and p are read from the MatCalc open database mc_fe v2.062
(standard SGTE unary values). Nothing is fitted.
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TDB = os.path.join(HERE, "external_data", "tdb", "mc_fe_v2062.tdb")
CACHE = os.path.join(HERE, "external_data", "tdb", "magnetic_params.json")
PHASE_TDB = {"FCC": "FCC_A1", "BCC": "BCC_A2", "HCP": "HCP_A3", "L12": "FCC_A1"}
AFM_P = {"FCC_A1": (-3.0, 0.28), "BCC_A2": (-1.0, 0.40), "HCP_A3": (-3.0, 0.28)}


def load_params():
    """{phase_tdb: {EL: (TC, BMAGN)}} for pure elements."""
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    txt = open(TDB, encoding="latin-1").read()
    out = {p: {} for p in AFM_P}
    for kind, ph, el, val in re.findall(
            r"PARAM[A-Z]*\s+(TC|BMAGN)\((FCC_A1|BCC_A2|HCP_A3),([A-Z]{1,2}):VA;0\)\s+\S+\s+([+-]?[0-9.]+)\s*;", txt):
        tc, bm = out[ph].get(el, (0.0, 0.0))
        out[ph][el] = (float(val), bm) if kind == "TC" else (tc, float(val))
    json.dump(out, open(CACHE, "w"), indent=1)
    return out


def _f(tau, p):
    """IHJ function f(tau) and df/dtau."""
    A = 518.0 / 1125.0 + 11692.0 / 15975.0 * (1.0 / p - 1.0)
    if tau <= 1.0:
        c = 474.0 / 497.0 * (1.0 / p - 1.0)
        f = 1.0 - (79.0 / (140.0 * p) / tau + c * (tau ** 3 / 6 + tau ** 9 / 135 + tau ** 15 / 600)) / A
        df = -(-79.0 / (140.0 * p) / tau ** 2 + c * (tau ** 2 / 2 + tau ** 8 / 15 + tau ** 14 / 40)) / A
    else:
        f = -(tau ** -5 / 10 + tau ** -15 / 315 + tau ** -25 / 1500) / A
        df = (tau ** -6 / 2 + tau ** -16 / 21 + tau ** -26 / 60) / A
    return f, df


class Magnetic:
    """Per-system magnetic term: value and gradient of G_mag/RT in a phase with composition y."""

    def __init__(self, elements, T):
        P = load_params()
        self.T = float(T)
        self.tc, self.bm, self.afm, self.p = {}, {}, {}, {}
        for b, ph in PHASE_TDB.items():
            self.tc[b] = np.array([P[ph].get(e.upper(), (0.0, 0.0))[0] for e in elements])
            self.bm[b] = np.array([P[ph].get(e.upper(), (0.0, 0.0))[1] for e in elements])
            self.afm[b], self.p[b] = AFM_P[ph]

    def active(self, b):
        return b in self.tc and (np.any(self.tc[b] != 0) or np.any(self.bm[b] != 0))

    def g(self, b, y):
        """(G_mag/RT, d/dy) for composition y (1-D)."""
        y = np.asarray(y, float)
        if not self.active(b):
            return 0.0, np.zeros_like(y)
        tc_raw, bm_raw = y @ self.tc[b], y @ self.bm[b]
        stc = 1.0 / self.afm[b] if tc_raw < 0 else 1.0
        sbm = 1.0 / self.afm[b] if bm_raw < 0 else 1.0
        tc, beta = tc_raw * stc, bm_raw * sbm
        if tc < 1e-6 or beta < 1e-12:
            return 0.0, np.zeros_like(y)
        tau = self.T / tc
        f, df = _f(tau, self.p[b])
        lb = np.log(beta + 1.0)
        dtc = self.tc[b] * stc
        dbeta = self.bm[b] * sbm
        grad = f * dbeta / (beta + 1.0) + lb * df * (-self.T / tc ** 2) * dtc
        return lb * f, grad

    def g_batch(self, b, Y):
        Y = np.atleast_2d(Y)
        vals = np.zeros(Y.shape[0])
        grads = np.zeros_like(Y)
        if not self.active(b):
            return vals, grads
        for k in range(Y.shape[0]):
            vals[k], grads[k] = self.g(b, Y[k])
        return vals, grads
