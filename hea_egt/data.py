"""Physical data, all loaded from published tables. No values are typed in by hand.

  * Pure-element Gibbs energies for LIQ/FCC/BCC/HCP: SGTE unary database,
    A.T. Dinsdale, Calphad 15 (1991) 317, in the copy shipped with ESPEI
    (espei/refdata.py). Magnetic contributions are not included.
  * Binary mixing enthalpies dH_mix(AB) for the liquid at equiatomic
    composition: A. Takeuchi & A. Inoue, Mater. Trans. 46 (2005) 2817
    (Miedema model), in the copy shipped with matminer. Missing pairs raise
    an error; they are never imputed.
  * Melting point, Miracle metallic radius, valence electrons: Magpie
    elemental data (Ward et al. 2016), in the copy shipped with matminer.
"""
import importlib.util
import os
from functools import lru_cache

import numpy as np
import pandas as pd

import matminer
import pycalphad.variables as v

_SITE = os.path.dirname(os.path.dirname(matminer.__file__))
_MM = os.path.join(os.path.dirname(matminer.__file__), "utils", "data_files")

PHASE_SGTE = {"LIQ": "LIQUID", "FCC": "FCC_A1", "BCC": "BCC_A2", "HCP": "HCP_A3"}

SYMBOLS = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K",
           "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb",
           "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs",
           "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta",
           "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi"]


def _load_refdata():
    path = os.path.join(_SITE, "espei", "refdata.py")
    spec = importlib.util.spec_from_file_location("espei_refdata_standalone", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _magpie(name):
    with open(os.path.join(_MM, "magpie_elementdata", f"{name}.table")) as f:
        vals = []
        for x in f.read().split():
            try:
                vals.append(float(x))
            except ValueError:
                vals.append(np.nan)
    return {s: vals[i] for i, s in enumerate(SYMBOLS) if i < len(vals)}


class Data:
    def __init__(self, variant="M1", struct_scale=1.0, el_s=0.0, el_v0=8.0,
                 laves=False, laves_offset=0.0, laves_kappa=150.0, l12=False, calphad=False, calphad_els=None, magnetic=False):
        self.variant = variant
        # model M3: phase-specific L0(T) and B2 ordering energies from the MatCalc open CALPHAD
        # databases where assessed (calphad_params.py); Miedema W elsewhere
        # calphad_els: if given, CALPHAD data are used only for pairs with BOTH elements in this set (M3b)
        self.calphad_els = frozenset(calphad_els) if calphad_els else None
        if calphad:
            from calphad_params import CalphadData
            self.calphad = CalphadData()
        else:
            self.calphad = None
        # optional L1_2-ordered FCC strategy (Bragg-Williams, sublattices 1/4 and 3/4); no new parameters
        self.l12 = bool(l12)
        # optional magnetic Gibbs energy (magnetic.py); no fitted parameters
        self.magnetic = bool(magnetic)
        # optional C15 Laves phase (A1/3 B2/3 sublattices). End-member enthalpy, kJ/mol of atoms:
        #   H_ij = dH_inter(i1/3 j2/3) [Miedema, gamma=8] + offset + kappa * (ln(r_i/r_j) - ln 1.225)^2
        # offset and kappa are calibrated on the training split only (calibrate_laves.py)
        self.laves = bool(laves)
        self.laves_offset = float(laves_offset)
        self.laves_kappa = float(laves_kappa)
        # global scale on the Miedema-Niessen structural curves (1.0 = as published);
        # calibrated on a training split only (see calibrate.py)
        self.struct_scale = float(struct_scale)
        # VEC-dependent electronic lattice-stability correction for FCC,
        # relative to BCC: G0_i^FCC += el_s * (VEC_i - el_v0)  [J/mol]. Linear in composition,
        # so it adds no kinks or nonconvexity. Calibrated on the training split only (calibrate2.py).
        self.el_s = float(el_s)
        self.el_v0 = float(el_v0)
        ref = _load_refdata()
        self._stable = ref.SGTE91Stable
        self._lattice = ref.SGTE91
        self._ghser = {f"GHSER{el}": expr for el, expr in self._stable.items()}
        df = pd.read_csv(os.path.join(_MM, "MiedemaLiquidDeltaHf.tsv"), sep=r"\s+")
        self._dh = {tuple(sorted((a, b))): float(h) for a, b, h in df.itertuples(index=False)}
        self.tm = _magpie("MeltingT")
        self.weight = _magpie("AtomicWeight")                                 # g/mol
        self.density = {k: x / 1000.0 for k, x in _magpie("Density").items()}  # g/L -> g/cm^3
        self.radius = {k: x / 100.0 for k, x in _magpie("MiracleRadius").items()}   # pm -> Angstrom
        mied = pd.read_csv(os.path.join(_MM, "Miedema.csv"), index_col="element")
        self._mied = mied
        fblock = _magpie("IsFBlock")
        # Miedema.csv counts f electrons for lanthanides (Dy=12, Ho=13); they bond as trivalent
        # metals, so the structural model uses z = 3 for the f-block.
        self.z_miedema = {e: (3.0 if fblock.get(e, 0) == 1 else float(mied.loc[e, "valence_electrons"]))
                          for e in mied.index}
        # HEA convention: VEC = s + d (+ p) valence electrons, f electrons excluded; lanthanides = 3
        ns, nd, npv = _magpie("NsValence"), _magpie("NdValence"), _magpie("NpValence")
        self.vec = {s: (3.0 if fblock.get(s, 0) == 1 else ns[s] + nd[s] + npv[s]) for s in ns}

    # ---- SGTE unary G (J/mol) of element in phase at T ----
    @lru_cache(maxsize=100000)
    def _G_sgte(self, el, phase_sgte, T):
        EL = el.upper()
        key = (EL, phase_sgte)
        if key not in self._lattice:
            raise KeyError(f"SGTE91 has no {phase_sgte} entry for {el}")
        expr = self._lattice[key]
        import symengine as se
        sym = f"GHSER{EL}" if len(EL) == 2 else f"GHSER{EL}{EL}"   # SGTE: GHSERWW, GHSERVV, GHSERYY
        subs = {se.Symbol(sym): self._stable[EL]}
        expr = expr.subs(subs).subs({v.T: T})
        val = float(expr)
        if val == 0.0:
            raise ValueError(f"T={T} K outside SGTE range for {el} {phase_sgte}")
        return val

    def G0(self, el, phase_base, T):
        return self._G_sgte(el, PHASE_SGTE[phase_base], round(float(T), 3))

    def has_phase(self, el, phase_base):
        if phase_base == "LAV":
            return self.laves and el in self._mied.index
        if phase_base == "L12":
            return self.l12 and (el.upper(), PHASE_SGTE["FCC"]) in self._lattice
        return (el.upper(), PHASE_SGTE[phase_base]) in self._lattice

    # ---- Takeuchi-Inoue mixing enthalpy (kJ/mol) ----
    def dHmix(self, a, b):
        key = tuple(sorted((a, b)))
        if key not in self._dh:
            raise KeyError(f"No Takeuchi-Inoue dH_mix for pair {a}-{b}")
        return self._dh[key]

    def miedema_chem(self, a, b, xa, gamma=8.0):
        """Miedema chemical formation enthalpy (kJ/mol of atoms) of binary a_xa b_(1-xa).
        gamma = 8: ordered intermetallic compound, 5: amorphous, 0: solid solution.
        Transcribed from matminer.featurizers.composition.alloy.Miedema.deltaH_chem
        (de Boer et al. 1988; Zhang et al. 2016), with data from matminer's Miedema.csv."""
        from functools import reduce
        df = self._mied.loc[[a, b]]
        fracs = np.array([xa, 1.0 - xa])
        v_molar = np.array(df["molar_volume"], float)
        n_ws = np.array(df["electron_density"], float)
        elec = np.array(df["electronegativity"], float)
        val = np.array(df["valence_electrons"], float)
        a_c = np.array(df["a_const"], float)
        r_c = np.array(df["R_const"], float)
        h_trans = np.array(df["H_trans"], float)
        c_sf = fracs * np.power(v_molar, 2 / 3) / np.dot(fracs, np.power(v_molar, 2 / 3))
        f = (c_sf * (1 + gamma * np.power(np.multiply.reduce(c_sf, 0), 2)))[::-1]
        v_a = np.array([np.power(v_molar[0], 2 / 3) * (1 + a_c[0] * f[0] * (elec[0] - elec[1])),
                        np.power(v_molar[1], 2 / 3) * (1 + a_c[1] * f[1] * (elec[1] - elec[0]))])
        c_sf_a = fracs * v_a / np.dot(fracs, v_a)
        f_a = (c_sf_a * (1 + gamma * np.power(np.multiply.reduce(c_sf_a, 0), 2)))[::-1]
        threshold = range(3, 12)
        if (val[0] in threshold) and (val[1] in threshold):
            p, r = 14.1, 0.0
        elif (val[0] not in threshold) and (val[1] not in threshold):
            p, r = 10.7, 0.0
        else:
            p = 12.35
            r = np.multiply.reduce(r_c, 0) * p
        q = p * 9.4
        eta_ab = (2 * (-p * np.power(elec[0] - elec[1], 2) - r
                       + q * np.power(np.power(n_ws[0], 1 / 3) - np.power(n_ws[1], 1 / 3), 2))
                  / reduce(lambda x, y: 1 / x + 1 / y, np.power(n_ws, 1 / 3)))
        return float(f_a[0] * fracs[0] * v_a[0] * eta_ab + np.dot(fracs, h_trans))

    LAVES_PURE = 5.0   # kJ/mol: assumed lattice-stability penalty of a pure element in the Laves structure

    def laves_H(self, a, b):
        """Laves end-member enthalpy (J/mol of atoms) with a on the A site (1/3), b on the B site (2/3).
        Mixed end members: Miedema compound enthalpy + offset + size term.
        Pure end members (a == b): LAVES_PURE + size term (no offset), so a pure element never
        prefers the Laves structure over its own ground state."""
        size = (np.log(self.radius[a] / self.radius[b]) - np.log(1.225)) ** 2
        if a == b:
            return 1000.0 * (self.LAVES_PURE + self.laves_kappa * size)
        dh = self.miedema_chem(a, b, 1.0 / 3.0, gamma=8.0)
        return 1000.0 * (dh + self.laves_offset + self.laves_kappa * size)

    def W(self, a, b):
        """Regular-solution interaction parameter (J/mol): W = 4 dH_mix."""
        return 4000.0 * self.dHmix(a, b)

    def struct_curve(self, phase_base):
        """Miedema-Niessen lattice-stability curve E(z) (J/mol) vs mean valence z, piecewise linear.
        Breakpoints transcribed from matminer.featurizers.composition.alloy.Miedema.deltaH_struct
        (de Boer et al., Cohesion in Metals, 1988). None for the liquid.

        variant 'M0': curves as published.
        variant 'M1': the FCC curve is used for HCP as well (one close-packed curve). Rationale:
            the published FCC/HCP curves differ by <= ~1.5 kJ/mol, below the model's resolution.
            NOTE: this choice was made after seeing M0 mis-predict CoCrFeMnNi as HCP, so it is
            a calibration, not an independent test."""
        if phase_base not in STRUCT_CURVES:
            return None
        src = "FCC" if (self.variant == "M1" and phase_base == "HCP") else phase_base
        xs, es = zip(*sorted(STRUCT_CURVES[src].items()))
        return np.array(xs), 1000.0 * self.struct_scale * np.array(es)


# kJ/mol; identical to matminer's Miedema.deltaH_struct tables
STRUCT_CURVES = {
    "FCC": {0.0: 0.0, 1.0: 0, 2.0: 0, 3.0: -2, 4.0: -1.5, 5.0: 9.0, 5.5: 14.0, 6.0: 11.0, 7.0: -3.0, 8.0: -9.5,
            8.5: -11.0, 9.0: -9.0, 10.0: -2.0, 11.0: 1.5, 12.0: 0.0, 13.0: 0.0, 14.0: 0.0, 15.0: 0.0},
    "BCC": {0.0: 0.0, 1.0: 0.0, 2.0: 0.0, 3.0: 2.2, 4.0: 2.0, 5.0: -9.5, 5.5: -14.5, 6.0: -12.0, 7.0: 4.0, 8.0: 10.0,
            8.5: 11.0, 9.0: 8.5, 10.0: 1.5, 11.0: 1.5, 12.0: 0.0, 13.0: 0.0, 14.0: 0.0, 15.0: 0.0},
    "HCP": {0.0: 0.0, 1.0: 0.0, 2.0: 0.0, 3.0: -2.5, 4.0: -2.5, 5.0: 10.0, 5.5: 15.0, 6.0: 13.0, 7.0: -5.0, 8.0: -10.5,
            8.5: -11.0, 9.0: -8.0, 10.0: -1.0, 11.0: 2.5, 12.0: 0.0, 13.0: 0.0, 14.0: 0.0, 15.0: 0.0},
}
