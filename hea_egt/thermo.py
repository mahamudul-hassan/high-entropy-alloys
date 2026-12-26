"""Thermodynamic payoff model for the HEA evolutionary game.

Players are the elements and strategies are the phases. An element's payoff
for a phase is minus its chemical potential in that phase, measured in
units of RT. The game is therefore a potential game whose potential is -G.

Molar Gibbs energy of phase p at composition y (units of RT):
  g_p(y) = sum y_i G0_i^p                    SGTE unary lattice stabilities
         + sum y_i ln y_i                    ideal configurational entropy
         + sum_{i<j} y_i y_j W_ij            chemical mixing (Takeuchi-Inoue / Miedema)
         + E_p(zbar) - sum y_i E_p(z_i)      Miedema-Niessen structural excess
                                             (solid phases only; zbar = sum y_i z_i)
The structural excess is zero for a pure element, so it does not
double-count the SGTE lattice stabilities. It is the only term that
distinguishes FCC, BCC and HCP mixing.

BCC is modelled with two sublattices a, b (y = (a+b)/2). This is
Bragg-Williams nearest-neighbour B2 ordering, and it adds no new
parameters:
  entropy  (1/2) sum (a ln a + b ln b)
  chemical (1/2) sum_{i!=j} a_i b_j W_ij
When a = b the phase is disordered A2; when a != b it is ordered B2.
"""
import numpy as np
from scipy.optimize import minimize

R = 8.314462618
PHASES = ("LIQ", "FCC", "FCC#2", "HCP", "BCC", "BCC#2", "LAV", "L12")   # LAV / L12 only when enabled in Data


def fix_eta_batch(y, e, frac=1.0, ymin=2e-12):
    """Valid B2 order parameter per row: sum(e)=0 exactly and |e_i| <= frac*y_i - ymin,
    so that a = y+e and b = y-e are both compositions (sum 1, positive)."""
    lim = np.maximum(frac * y - ymin, 0.0)
    e = np.clip(e, -lim, lim)
    pos = np.where(e > 0, e, 0).sum(-1, keepdims=True)
    neg = -np.where(e < 0, e, 0).sum(-1, keepdims=True)
    sp = np.where(pos > neg, neg / np.maximum(pos, 1e-300), 1.0)
    sn = np.where(neg > pos, pos / np.maximum(neg, 1e-300), 1.0)
    return np.where(e > 0, e * sp, e * sn)


def fix_lav_batch(y, d, ymin=2e-12):
    """Valid Laves order parameter per row: u = y + 2d >= 0, v = y - d >= 0, sum(d) = 0 exactly."""
    lo = -np.maximum(0.5 * y - ymin, 0.0)
    hi = np.maximum(y - ymin, 0.0)
    d = np.clip(d, lo, hi)
    pos = np.where(d > 0, d, 0).sum(-1, keepdims=True)
    neg = -np.where(d < 0, d, 0).sum(-1, keepdims=True)
    sp = np.where(pos > neg, neg / np.maximum(pos, 1e-300), 1.0)
    sn = np.where(neg > pos, pos / np.maximum(neg, 1e-300), 1.0)
    return np.where(d > 0, d * sp, d * sn)


def fix_l12_batch(y, e, ymin=2e-12):
    """Valid L1_2 order parameter per row: a = y + 3e >= 0 (1/4 sublattice), b = y - e >= 0 (3/4),
    sum(e) = 0 exactly."""
    lo = -np.maximum(y / 3.0 - ymin, 0.0)
    hi = np.maximum(y - ymin, 0.0)
    e = np.clip(e, lo, hi)
    pos = np.where(e > 0, e, 0).sum(-1, keepdims=True)
    neg = -np.where(e < 0, e, 0).sum(-1, keepdims=True)
    sp = np.where(pos > neg, neg / np.maximum(pos, 1e-300), 1.0)
    sn = np.where(neg > pos, pos / np.maximum(neg, 1e-300), 1.0)
    return np.where(e > 0, e * sp, e * sn)


def base(phase):
    return phase.split("#")[0]


def is_bcc(phase):
    return base(phase) == "BCC"


def is_lav(phase):
    return base(phase) == "LAV"


def is_l12(phase):
    return base(phase) == "L12"


def has_order(phase):
    """Phases with an internal sublattice order parameter (B2-capable BCC: eta; Laves: d; L1_2: e)."""
    return is_bcc(phase) or is_lav(phase) or is_l12(phase)


class AlloySystem:
    """Fixed physical data for one element set at one temperature (dimensionless, /RT)."""

    def __init__(self, elements, T, D, phases=PHASES):
        self.el = list(elements)
        self.k = len(self.el)
        self.T = float(T)
        self.RT = R * self.T
        self.phases = [p for p in phases if not (is_l12(p) and not getattr(D, "l12", False))]
        if any(is_l12(p) for p in self.phases) and "FCC" not in self.phases:
            self.phases = [p for p in self.phases if not is_l12(p)]
        self.bases = sorted({base(p) for p in self.phases})
        raw = {b: np.array([D.G0(e, b, self.T) for e in self.el]) for b in self.bases if b not in ("LAV", "L12")}
        el_s = getattr(D, "el_s", 0.0)
        if el_s:
            vec = np.array([D.vec[e] for e in self.el])
            for b in ("FCC",):          # FCC only: the VEC trend is an FCC-vs-BCC rule; HCP/RE alloys untouched
                if b in raw:
                    raw[b] = raw[b] + el_s * (vec - D.el_v0)
        shift = np.min(np.vstack(list(raw.values())), axis=0)
        self.G0 = {b: (v - shift) / self.RT for b, v in raw.items()}
        if "L12" in self.bases:               # L1_2 is an ordered FCC: same lattice stabilities
            self.G0["L12"] = self.G0["FCC"]
        solid_raw = np.min(np.vstack([raw[b] for b in ("FCC", "BCC", "HCP") if b in raw]), axis=0)
        if "LAV" in self.bases:
            # Laves end members G_ij = 1/3 G*_i + 2/3 G*_j + H_ij (G* = solid ground state), same shift
            gs = (solid_raw - shift)
            H = np.array([[D.laves_H(a, b) for b in self.el] for a in self.el])
            self.GL = (gs[:, None] / 3.0 + 2.0 * gs[None, :] / 3.0 + H) / self.RT
        W = np.zeros((self.k, self.k))
        for i in range(self.k):
            for j in range(i + 1, self.k):
                W[i, j] = W[j, i] = D.W(self.el[i], self.el[j])
        # Phase-specific interaction matrices (/RT). Default (M1, M2): one Miedema W for every phase.
        # Wb["BCC"] is the cross-sublattice (ordering) matrix Wo; the disordered BCC excess is
        # Wo + Dbcc, i.e. g_BCC = ... + 0.5 a.Wo.b + 0.5 y.Dbcc.y  (Dbcc = 0 reproduces M1 exactly).
        cd = getattr(D, "calphad", None)
        self.Wb = {b: W / self.RT for b in ("LIQ", "FCC", "HCP", "BCC", "L12")}
        self.Dbcc = np.zeros((self.k, self.k))
        self.cov = None
        if cd is not None:
            ce = getattr(D, "calphad_els", None)
            ok = lambda i, j: ce is None or (self.el[i] in ce and self.el[j] in ce)
            n_cal = n_tot = n_b2 = 0
            for b in ("LIQ", "FCC", "HCP", "BCC"):
                Mb = W.copy()
                for i in range(self.k):
                    for j in range(i + 1, self.k):
                        v = cd.l0(b, self.el[i], self.el[j], self.T) if ok(i, j) else None
                        n_tot += 1
                        if v is not None:
                            Mb[i, j] = Mb[j, i] = v
                            n_cal += 1
                self.Wb[b] = Mb / self.RT
            Wd = self.Wb["BCC"] * self.RT
            Wo = Wd.copy()                               # Bragg-Williams default (= M1 behaviour)
            for i in range(self.k):
                for j in range(i + 1, self.k):
                    E = cd.b2(self.el[i], self.el[j], self.T) if ok(i, j) else None
                    if E is not None:                  # fully ordered excess (Wd + Wo)/4 = E
                        Wo[i, j] = Wo[j, i] = 4.0 * E - Wd[i, j]
                        n_b2 += 1
            self.Wb["BCC"] = Wo / self.RT
            self.Dbcc = (Wd - Wo) / self.RT
            self.Wb["L12"] = self.Wb["FCC"]
            self.cov = dict(calphad_pairs=n_cal, all_pairs=n_tot, b2_pairs=n_b2)
        # legacy single matrix: only meaningful when every phase shares it
        self.W = W / self.RT if cd is None else None
        self.z = np.array([D.z_miedema[e] for e in self.el])
        # optional magnetic Gibbs energy (SGTE / Inden-Hillert-Jarl, linear mixing of pure-element TC, BMAGN)
        self.mag = None
        if getattr(D, "magnetic", False):
            from magnetic import Magnetic
            self.mag = Magnetic(self.el, T)
        self.curve = {}
        for b in self.bases:
            cv = D.struct_curve("FCC" if b == "L12" else b)
            if cv is not None:
                xs, es = cv
                self.curve[b] = (xs, es / self.RT, np.interp(self.z, xs, es / self.RT))

    # ---------------- structural excess ----------------
    KINK_TOL = 1e-4   # solver round-off puts kinked states ~1e-6 off the breakpoint

    def _struct(self, b, y, side="right"):
        """Structural excess plus (if enabled) magnetic energy: (value, d/dy), both /RT."""
        sv, ds = self._struct_only(b, y, side)
        if self.mag is not None:
            mv, md = self.mag.g(b, y)
            sv, ds = sv + mv, ds + md
        return sv, ds

    def _struct_only(self, b, y, side="right"):
        """Return (s, ds/dy) for phase base b; zeros for liquid.
        At a breakpoint of the piecewise-linear curve, `side` picks the left or right slope
        (the two ends of the subgradient)."""
        if b not in self.curve:
            return 0.0, np.zeros_like(y)
        xs, es, e_i = self.curve[b]
        zb = y @ self.z
        E = np.interp(zb, xs, es)
        m = int(np.argmin(np.abs(xs - zb)))          # nearest breakpoint (zbar may sit just below it)
        if 0 < m < len(xs) - 1 and abs(zb - xs[m]) < self.KINK_TOL:
            j = m - 1 if side == "left" else m      # the two segments meeting at the kink
        else:
            j = int(np.clip(np.searchsorted(xs, zb, side="right") - 1, 0, len(xs) - 2))
        slope = (es[j + 1] - es[j]) / (xs[j + 1] - xs[j])
        return E - y @ e_i, slope * self.z - e_i

    def at_kink(self, phase, y):
        """True if the phase's mean valence sits on an interior breakpoint of its structural curve."""
        b = base(phase)
        if b not in self.curve:
            return False
        xs = self.curve[b][0]
        zb = np.asarray(y) @ self.z
        return bool(np.any(np.abs(xs[1:-1] - zb) < self.KINK_TOL))

    def _struct_batch(self, b, y):
        sv, ds = self._struct_batch_only(b, y)
        if self.mag is not None:
            mv, md = self.mag.g_batch(b, y)
            sv, ds = sv + mv, ds + md
        return sv, ds

    def _struct_batch_only(self, b, y):
        if b not in self.curve:
            return np.zeros(y.shape[0]), np.zeros_like(y)
        xs, es, e_i = self.curve[b]
        zb = y @ self.z
        E = np.interp(zb, xs, es)
        j = np.clip(np.searchsorted(xs, zb, side="right") - 1, 0, len(xs) - 2)
        slope = (es[j + 1] - es[j]) / (xs[j + 1] - xs[j])
        return E - y @ e_i, slope[:, None] * self.z[None, :] - e_i[None, :]

    # ---------------- molar Gibbs energies ----------------
    def g_dis(self, b, y):
        y = np.clip(y, 1e-300, 1)
        return y @ self.G0[b] + np.sum(y * np.log(y)) + 0.5 * y @ self.Wb[b] @ y + self._struct(b, y)[0]

    def g_bcc_ab(self, a, bb):
        a = np.clip(a, 1e-300, 1); bb = np.clip(bb, 1e-300, 1)
        y = 0.5 * (a + bb)
        return (y @ self.G0["BCC"] + 0.5 * (np.sum(a * np.log(a)) + np.sum(bb * np.log(bb)))
                + 0.5 * a @ self.Wb["BCC"] @ bb + 0.5 * y @ self.Dbcc @ y + self._struct("BCC", y)[0])

    # ---------------- L1_2-ordered FCC (sublattices 1/4 a, 3/4 b) ----------------
    # Bragg-Williams on the FCC lattice, no new parameters. Per atom there are 3 a-b and 3 b-b
    # nearest-neighbour bonds (of 6), so the pair energy is (1/4) a.W.b + (1/4) b.W.b, which
    # reduces to (1/2) y.W.y when a = b = y (disordered FCC).
    def g_l12(self, a, b, side="right"):
        a = np.clip(a, 1e-300, 1); b = np.clip(b, 1e-300, 1)
        y = 0.25 * a + 0.75 * b
        return (y @ self.G0["L12"] + 0.25 * (a @ np.log(a)) + 0.75 * (b @ np.log(b))
                + 0.25 * a @ self.Wb["L12"] @ b + 0.25 * b @ self.Wb["L12"] @ b + self._struct("L12", y, side)[0])

    def _l12_grads(self, a, b, side="right"):
        a = np.clip(a, 1e-300, 1); b = np.clip(b, 1e-300, 1)
        y = 0.25 * a + 0.75 * b
        ds = self._struct("L12", y, side)[1]
        G0 = self.G0["L12"]
        ga = 0.25 * (G0 + np.log(a) + 1 + self.Wb["L12"] @ b + ds)
        gb = 0.75 * (G0 + np.log(b) + 1 + ds) + 0.25 * self.Wb["L12"] @ a + 0.5 * self.Wb["L12"] @ b
        return ga, gb

    def relax_l12(self, y, iters=3):
        """Minimise the L1_2 g over e (a = y + 3e, b = y - e, sum e = 0); multi-start L-BFGS over a."""
        y = np.clip(np.asarray(y, float), 1e-300, 1)
        k = self.k

        def sm(z):
            w = np.exp(z - z.max()); return w / w.sum()

        def f(z):
            a = sm(z)
            b = (4 * y - a) / 3
            if np.any(b <= 0):
                return 1e6, np.zeros(k)
            ga, gb = self._l12_grads(a, b)
            grad_a = ga - gb / 3.0
            return self.g_l12(a, b), a * (grad_a - a @ grad_a)

        best = None
        starts = [np.log(y)] + [np.log(np.clip(y * (1 + 0.9 * s), 1e-12, None))
                                for s in np.random.default_rng(0).uniform(-1, 1, (iters, k))]
        for i in range(k):                 # element i enriched on the 1/4 sublattice (b stays >= 0)
            a0 = y.copy()
            a0[i] = min(4 * y[i], 0.95)
            rest = np.arange(k) != i
            a0[rest] = y[rest] * (1 - a0[i]) / max(1 - y[i], 1e-12)
            starts.append(np.log(np.clip(a0, 1e-12, None)))
        for s0 in starts:
            r = minimize(f, s0, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
            if best is None or r.fun < best.fun:
                best = r
        a = sm(best.x)
        return (a - y) / 3.0, float(best.fun)          # e with a = y + 3e

    # ---------------- Laves (C15, A1/3 B2/3) ----------------
    def g_lav(self, u, v):
        """g = u.GL.v + (1/3) sum u ln u + (2/3) sum v ln v  (u: A sublattice, v: B sublattice)."""
        u = np.clip(u, 1e-300, 1); v = np.clip(v, 1e-300, 1)
        return u @ self.GL @ v + (u @ np.log(u)) / 3.0 + 2.0 * (v @ np.log(v)) / 3.0

    def _lav_dgdu_dgdv(self, u, v):
        u = np.clip(u, 1e-300, 1); v = np.clip(v, 1e-300, 1)
        return self.GL @ v + (np.log(u) + 1) / 3.0, self.GL.T @ u + 2.0 * (np.log(v) + 1) / 3.0

    def relax_lav(self, y, iters=3):
        """Minimise the Laves g over d (u = y + 2d, v = y - d, sum d = 0); multi-start L-BFGS."""
        y = np.clip(np.asarray(y, float), 1e-300, 1)
        k = self.k

        def sm(z):
            w = np.exp(z - z.max()); return w / w.sum()

        # parameterise by the A-sublattice composition u (simplex); v = (3y - u)/2 must stay >= 0
        def f(z):
            u = sm(z)
            v = (3 * y - u) / 2
            if np.any(v <= 0):
                return 1e6, np.zeros(k)
            gu, gv = self._lav_dgdu_dgdv(u, v)
            grad_u = gu - 0.5 * gv
            val = self.g_lav(u, v)
            return val, u * (grad_u - u @ grad_u)

        best = None
        starts = [np.log(y)] + [np.log(np.clip(y * (1 + 0.5 * s), 1e-12, None))
                                for s in np.random.default_rng(0).uniform(-1, 1, (iters, k))]
        for s in starts:
            r = minimize(f, s, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
            if best is None or r.fun < best.fun:
                best = r
        u = sm(best.x)
        return (u - y) / 2.0, float(best.fun)          # d with u = y + 2d

    def relax_order(self, y):
        """Minimise BCC g over the order parameter eta (a=y+eta, b=y-eta, sum eta=0)."""
        y = np.clip(y, 1e-300, 1)
        k = self.k

        def f(e_free):
            e = np.append(e_free, -np.sum(e_free))
            a, b = y + e, y - e
            if np.any(a <= 0) or np.any(b <= 0):
                return 1e6
            return self.g_bcc_ab(a, b)

        best = None
        rng = np.random.default_rng(0)
        starts = [np.zeros(k - 1)]
        for _ in range(3):
            e = rng.uniform(-1, 1, k) * y * 0.9
            e -= e.mean()
            if np.all(np.abs(e) < y):
                starts.append(e[:-1])
        for s in starts:
            r = minimize(f, s, method="Nelder-Mead", options=dict(maxiter=2000, xatol=1e-7, fatol=1e-10))
            if best is None or r.fun < best.fun:
                best = r
        return np.append(best.x, -np.sum(best.x)), best.fun

    def g(self, phase, y, eta=None):
        if is_l12(phase):
            if eta is None:
                e, val = self.relax_l12(y)
                return val, e
            return self.g_l12(y + 3 * eta, y - eta), eta
        if is_lav(phase):
            if eta is None:
                d, val = self.relax_lav(y)
                return val, d
            return self.g_lav(y + 2 * eta, y - eta), eta
        if is_bcc(phase):
            if eta is None:
                eta, val = self.relax_order(y)
                return val, eta
            return self.g_bcc_ab(y + eta, y - eta), eta
        return self.g_dis(base(phase), y), None

    # ---------------- chemical potentials (payoff = -mu) ----------------
    def mu(self, phase, y, eta=None, side="right"):
        """Chemical potentials (/RT) of every element in `phase` at composition y.
        At a kink of the structural curve, side='left'/'right' give the two ends of the
        subgradient; every convex combination of them is also a valid mu."""
        y = np.clip(np.asarray(y, float), 1e-300, 1)
        if is_l12(phase):
            if eta is None:
                eta, _ = self.relax_l12(y)
            a = np.clip(y + 3 * eta, 1e-300, 1); b = np.clip(y - eta, 1e-300, 1)
            g = self.g_l12(a, b, side)
            ga, gb = self._l12_grads(a, b, side)
            d = ga + gb                       # envelope: dg/dy_i along a = y+3e, b = y-e
            return g + d - y @ d
        if is_lav(phase):
            if eta is None:
                eta, _ = self.relax_lav(y)
            u = np.clip(y + 2 * eta, 1e-300, 1); v = np.clip(y - eta, 1e-300, 1)
            g = self.g_lav(u, v)
            gu, gv = self._lav_dgdu_dgdv(u, v)
            d = gu + gv                       # envelope: dg/dy_i along u = y+2d, v = y-d
            return g + d - y @ d
        if is_bcc(phase):
            if eta is None:
                eta, _ = self.relax_order(y)
            a = np.clip(y + eta, 1e-300, 1); b = np.clip(y - eta, 1e-300, 1)
            g = self.g_bcc_ab(a, b)
            d = (self.G0["BCC"] + 0.5 * (np.log(a) + np.log(b)) + 0.5 * self.Wb["BCC"] @ (a + b)
                 + self.Dbcc @ (0.5 * (a + b))
                 + self._struct("BCC", 0.5 * (a + b), side)[1])
        else:
            bb = base(phase)
            g = self.g_dis(bb, y)
            d = self.G0[bb] + np.log(y) + self.Wb[bb] @ y + self._struct(bb, y, side)[1]
        return g + d - y @ d

    def mu_range(self, phase, y, eta=None):
        """(mu_right, mu_left): equal unless the phase sits on a kink."""
        mr = self.mu(phase, y, eta, "right")
        if not self.at_kink(phase, y):
            return mr, mr
        return mr, self.mu(phase, y, eta, "left")

    # ---------------- invasion (tangent-plane) test ----------------
    def driving_force(self, phase, mu_ref, n_starts=6, seed=0):
        """min_y [g_phase(y) - y.mu_ref] (/RT). Negative => the phase can invade (nucleate).

        Multi-start L-BFGS over softmax-parameterised compositions with ANALYTIC gradients.
        This is the best-response computation of the game."""
        rng = np.random.default_rng(seed)
        k = self.k
        mu_ref = np.asarray(mu_ref)

        def sm(zz):
            y = np.exp(zz - zz.max()); return y / y.sum()

        def proj(y, dfdy):           # chain rule through softmax
            return y * (dfdy - y @ dfdy)

        if is_l12(phase):
            def fg(zz):
                a, b = np.clip(sm(zz[:k]), 1e-300, 1), np.clip(sm(zz[k:]), 1e-300, 1)
                y = 0.25 * a + 0.75 * b
                f = self.g_l12(a, b) - y @ mu_ref
                ga, gb = self._l12_grads(a, b)
                return f, np.concatenate([proj(a, ga - 0.25 * mu_ref), proj(b, gb - 0.75 * mu_ref)])
            dim = 2 * k
            best, bx = np.inf, None
            starts = [np.zeros(dim)] + [rng.normal(0, 1.5, dim) for _ in range(n_starts - 1)]
            for i in range(k):
                for j in range(k):
                    if i != j:
                        s = np.full(dim, -3.0); s[i] = 3.0; s[k + j] = 3.0
                        starts.append(s)
            for s in starts:
                r = minimize(fg, s, jac=True, method="L-BFGS-B", options=dict(maxiter=1000, gtol=1e-9, ftol=1e-13))
                if r.fun < best:
                    best, bx = r.fun, r.x
            a, b = sm(bx[:k]), sm(bx[k:])
            self._last_eta = (a - b) / 4.0                 # e, with a = y + 3e, b = y - e
            return float(best), 0.25 * a + 0.75 * b

        if is_lav(phase):
            def fg(zz):
                u, v = np.clip(sm(zz[:k]), 1e-300, 1), np.clip(sm(zz[k:]), 1e-300, 1)
                y = u / 3.0 + 2.0 * v / 3.0
                f = self.g_lav(u, v) - y @ mu_ref
                gu, gv = self._lav_dgdu_dgdv(u, v)
                return f, np.concatenate([proj(u, gu - mu_ref / 3.0), proj(v, gv - 2.0 * mu_ref / 3.0)])
            dim = 2 * k
            best, bx = np.inf, None
            starts = [np.zeros(dim)] + [rng.normal(0, 1.5, dim) for _ in range(n_starts - 1)]
            for i in range(k):
                for j in range(k):
                    if i != j:
                        s = np.full(dim, -3.0); s[i] = 3.0; s[k + j] = 3.0
                        starts.append(s)
            for s in starts:
                r = minimize(fg, s, jac=True, method="L-BFGS-B", options=dict(maxiter=1000, gtol=1e-9, ftol=1e-13))
                if r.fun < best:
                    best, bx = r.fun, r.x
            u, v = sm(bx[:k]), sm(bx[k:])
            self._last_eta = (u - v) / 3.0                 # d, with u = y + 2d, v = y - d
            return float(best), u / 3.0 + 2.0 * v / 3.0

        if is_bcc(phase):
            G0 = self.G0["BCC"]

            def fg(zz):
                a, b = np.clip(sm(zz[:k]), 1e-300, 1), np.clip(sm(zz[k:]), 1e-300, 1)
                y = 0.5 * (a + b)
                s, ds = self._struct("BCC", y)
                Dy = self.Dbcc @ y
                f = (y @ G0 + 0.5 * (a @ np.log(a) + b @ np.log(b)) + 0.5 * a @ self.Wb["BCC"] @ b + 0.5 * y @ Dy
                     + s - y @ mu_ref)
                da = 0.5 * (G0 + np.log(a) + self.Wb["BCC"] @ b + Dy + ds - mu_ref)
                db = 0.5 * (G0 + np.log(b) + self.Wb["BCC"] @ a + Dy + ds - mu_ref)
                return f, np.concatenate([proj(a, da), proj(b, db)])
            dim = 2 * k
        else:
            bb = base(phase)
            G0 = self.G0[bb]

            def fg(zz):
                y = np.clip(sm(zz), 1e-300, 1)
                s, ds = self._struct(bb, y)
                Wy = self.Wb[bb] @ y
                f = y @ G0 + y @ np.log(y) + 0.5 * y @ Wy + s - y @ mu_ref
                return f, proj(y, G0 + np.log(y) + Wy + ds - mu_ref)
            dim = k

        starts = [np.zeros(dim)] + [rng.normal(0, 1.5, dim) for _ in range(n_starts - 1)]
        for i in range(k):
            s = np.full(dim, -3.0); s[i] = 3.0
            if dim == 2 * k:
                s[k + (i + 1) % k] = 3.0
                s2 = np.full(dim, -3.0); s2[i] = 3.0; s2[k + i] = 3.0
                starts.append(s2)
            starts.append(s)
        best, bx = np.inf, None
        for s in starts:
            r = minimize(fg, s, jac=True, method="L-BFGS-B", options=dict(maxiter=1000, gtol=1e-9, ftol=1e-13))
            if r.fun < best:
                best, bx = r.fun, r.x
        if dim == 2 * k:
            a, b = sm(bx[:k]), sm(bx[k:])
            self._last_eta = 0.5 * (a - b)
            return float(best), 0.5 * (a + b)
        self._last_eta = None
        return float(best), sm(bx)

    def driving_force_md(self, phase, mu_ref, n_starts=12, iters=400, step=0.5, seed=0):
        """Mirror-descent variant: fast but unreliable for strong interactions (not used)."""
        rng = np.random.default_rng(seed)
        k = self.k
        S = n_starts + k
        y0 = np.vstack([rng.dirichlet(np.ones(k), n_starts), 0.85 * np.eye(k) + 0.15 / k])
        mu_ref = np.asarray(mu_ref)
        if is_bcc(phase):
            la = np.log(y0)
            lb = np.log(np.roll(y0, 1, axis=0) if S > 1 else y0)
            G0 = self.G0["BCC"]
            for _ in range(iters):
                a = np.exp(la - la.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
                b = np.exp(lb - lb.max(1, keepdims=True)); b /= b.sum(1, keepdims=True)
                _, ds = self._struct_batch("BCC", 0.5 * (a + b))
                Dy = (0.5 * (a + b)) @ self.Dbcc
                ga = 0.5 * (G0 + np.log(a) + b @ self.Wb["BCC"] + Dy + ds - mu_ref)
                gb = 0.5 * (G0 + np.log(b) + a @ self.Wb["BCC"] + Dy + ds - mu_ref)
                la = np.log(a) - step * 2 * ga
                lb = np.log(b) - step * 2 * gb
            a = np.exp(la - la.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
            b = np.exp(lb - lb.max(1, keepdims=True)); b /= b.sum(1, keepdims=True)
            vals = np.array([self.g_bcc_ab(a[s], b[s]) - 0.5 * (a[s] + b[s]) @ mu_ref for s in range(S)])
            j = int(np.argmin(vals))
            self._last_eta = 0.5 * (a[j] - b[j])
            return float(vals[j]), 0.5 * (a[j] + b[j])
        bb = base(phase)
        G0 = self.G0[bb]
        ly = np.log(y0)
        for _ in range(iters):
            y = np.exp(ly - ly.max(1, keepdims=True)); y /= y.sum(1, keepdims=True)
            _, ds = self._struct_batch(bb, y)
            grad = G0 + np.log(y) + y @ self.Wb[bb] + ds - mu_ref
            ly = np.log(y) - step * grad
        y = np.exp(ly - ly.max(1, keepdims=True)); y /= y.sum(1, keepdims=True)
        vals = np.array([self.g_dis(bb, y[s]) - y[s] @ mu_ref for s in range(S)])
        j = int(np.argmin(vals))
        self._last_eta = None
        return float(vals[j]), y[j]

    def driving_force_scipy(self, phase, mu_ref, n_starts=6, seed=0):
        """Reference implementation (slow; numerical gradients). Kept for cross-checking."""
        """min_y [g_phase(y) - y.mu_ref] (/RT). Negative => the phase can invade (nucleate)."""
        rng = np.random.default_rng(seed)
        k = self.k

        def sm(zz):
            y = np.exp(zz - zz.max()); return y / y.sum()

        if is_bcc(phase):
            def f(zz):
                a, b = sm(zz[:k]), sm(zz[k:])
                return self.g_bcc_ab(a, b) - 0.5 * (a + b) @ mu_ref
            dim = 2 * k
        else:
            bb = base(phase)

            def f(zz):
                y = sm(zz)
                return self.g_dis(bb, y) - y @ mu_ref
            dim = k

        best, best_y, best_eta = np.inf, None, None
        starts = [np.zeros(dim)] + [rng.normal(0, 1.5, dim) for _ in range(n_starts - 1)]
        for i in range(k):
            s = np.full(dim, -3.0); s[i] = 3.0
            if dim == 2 * k:
                s[k + (i + 1) % k] = 3.0
            starts.append(s)
        for s in starts:
            r = minimize(f, s, method="L-BFGS-B", options=dict(maxiter=500))
            if r.fun < best:
                best = r.fun
                if dim == 2 * k:
                    av, bv = sm(r.x[:k]), sm(r.x[k:])
                    best_y, best_eta = 0.5 * (av + bv), 0.5 * (av - bv)
                else:
                    best_y, best_eta = sm(r.x), None
        self._last_eta = best_eta
        return best, best_y
