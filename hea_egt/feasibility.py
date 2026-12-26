"""Real-world solid-solution formability descriptors, used as feedback to the
outer optimizer, plus the independent VEC structure rule used only for
validation.

  dS_mix = -R sum c ln c
  dH_mix = sum_{i<j} 4 dH_ij c_i c_j               (Takeuchi & Inoue 2005)
  delta  = 100 sqrt(sum c (1 - r_i/rbar)^2)         (atomic size mismatch, %)
  Omega  = Tm dS_mix / |dH_mix|                     (Yang & Zhang 2012)
  VEC    = sum c VEC_i                              (Guo et al. 2011)

Solid-solution criteria in the feedback signal:
  Omega >= 1.1 and delta <= 6.6 %                   (Yang & Zhang 2012)
  -22 <= dH_mix <= 7 kJ/mol                         (Guo & Liu 2011)
Structure rule, used only for validation and not in the search reward:
  VEC >= 8.0 -> FCC;  VEC < 6.87 -> BCC;  else mixed (Guo et al. 2011)
"""
import numpy as np

R = 8.314462618


def descriptors(elements, c, D):
    c = np.asarray(c, float); c = c / c.sum()
    r = np.array([D.radius[e] for e in elements])
    tm = np.array([D.tm[e] for e in elements])
    vec = np.array([D.vec[e] for e in elements])
    dS = -R * np.sum(c * np.log(np.clip(c, 1e-12, 1)))
    dH = 0.0
    for i in range(len(elements)):
        for j in range(i + 1, len(elements)):
            dH += 4.0 * D.dHmix(elements[i], elements[j]) * c[i] * c[j]   # kJ/mol
    rbar = c @ r
    delta = 100 * np.sqrt(np.sum(c * (1 - r / rbar) ** 2))
    Tm = c @ tm
    omega = Tm * dS / (abs(dH) * 1000) if abs(dH) > 1e-9 else 1e3
    return dict(dS_mix=dS, dH_mix=dH, delta=delta, Omega=omega, Tm=Tm, VEC=c @ vec)


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def feasibility_score(d):
    """Soft score in [0,1] for the solid-solution formation criteria."""
    s_omega = _sig((min(d["Omega"], 50) - 1.1) / 0.15)
    s_delta = _sig((6.6 - d["delta"]) / 0.4)
    s_dh = _sig((d["dH_mix"] + 22) / 1.5) * _sig((7 - d["dH_mix"]) / 1.5)
    return float((s_omega + s_delta + s_dh) / 3.0), dict(
        Omega_ok=d["Omega"] >= 1.1, delta_ok=d["delta"] <= 6.6, dH_ok=-22 <= d["dH_mix"] <= 7)


def vec_rule(vec):
    if vec >= 8.0:
        return "FCC"
    if vec < 6.87:
        return "BCC"
    return "FCC+BCC"
