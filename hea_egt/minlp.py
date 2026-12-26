"""Inner solver: MINLP that finds the equilibrium of the HEA game.

The game has potential -G, so its stable equilibrium is the global minimum
of the total Gibbs energy. We solve that minimum as a mixed-integer
nonlinear program with SCIP (spatial branch-and-bound).

  variables  z_p in {0,1}          phase p present (strategy p is in the support)
             N_p in [0,1]          amount of phase p (moles of atoms)
             y_p,i                 composition of p (BCC: sublattices a_p,i, b_p,i)
             lambda_p,k (SOS2)     piecewise-linear Miedema structural energy E_p(zbar_p)
             g_p                   molar Gibbs energy of p (/RT)
  min   sum_p N_p g_p
  s.t.  sum_p N_p y_p,i = c_i                  mass balance for each player (element)
        N_p <= z_p,  sum_p z_p <= k            Gibbs phase rule
        g_p >= g_model(y_p)                    see thermo.py
        N_FCC >= N_FCC#2, N_BCC >= N_BCC#2     symmetry breaking

Every single-phase pure profile is supplied as a complete starting solution.
SCIP returns the best solution found within the time limit.

solve_game_equilibrium() wraps this MINLP in a best-response loop. After
each solve, the Nash/invasion test looks for a phase (strategy) with a
negative driving force. If one exists, that phase is added, by enabling a
second copy where needed, and the invader's composition is fed back as a
new starting solution. The loop stops when no strategy can invade, i.e.
the returned profile is certified as a Nash equilibrium of the game.
"""
import numpy as np
from pyscipopt import Model, log, quicksum

from thermo import AlloySystem, base, is_bcc, is_lav, is_l12, has_order, fix_eta_batch, fix_lav_batch, fix_l12_batch

YMIN = 1e-12


def _sos2_energy(m, p, sys, zbar_expr):
    xs, es, _ = sys.curve[base(p)]
    lo = np.max(xs[xs <= sys.z.min()])
    hi = np.min(xs[xs >= sys.z.max()])
    sel = (xs >= lo) & (xs <= hi)
    xk, ek = xs[sel], es[sel]
    if len(xk) == 1:
        return float(ek[0]), [], xk
    lam = [m.addVar(f"lam_{p}_{j}", lb=0.0, ub=1.0) for j in range(len(xk))]
    m.addCons(quicksum(lam) == 1.0)
    m.addCons(quicksum(lam[j] * xk[j] for j in range(len(xk))) == zbar_expr)
    m.addConsSOS2(lam, weights=list(range(1, len(xk) + 1)))
    return quicksum(lam[j] * ek[j] for j in range(len(xk))), lam, xk


def _fix_eta(y, e, frac=0.99):
    """Order parameter with sum(e) = 0 exactly and |e_i| <= frac*y_i - YMIN, so a, b stay in bounds."""
    lim = np.maximum(frac * y - YMIN, 0.0)
    e = np.clip(e, -lim, lim)
    pos, neg = e[e > 0].sum(), -e[e < 0].sum()
    if pos > neg and pos > 0:
        e[e > 0] *= neg / pos
    elif neg > pos and neg > 0:
        e[e < 0] *= pos / neg
    return e


def _lam_values(xk, zb):
    lam = np.zeros(len(xk))
    if len(xk) == 1:
        return lam
    j = int(np.clip(np.searchsorted(xk, zb, side="right") - 1, 0, len(xk) - 2))
    t = (zb - xk[j]) / (xk[j + 1] - xk[j])
    lam[j], lam[j + 1] = 1 - t, t
    return lam


def solve_equilibrium(sys: AlloySystem, c, time_limit=5.0, gap=1e-4, starts=(), verbose=False, debug=False):
    """starts: list of dicts {phase: (N, y, eta)} given to SCIP as complete solutions.
    The SCIP model omits the (smooth) magnetic term; with it enabled, the model is built without it so the
    warm starts are consistent, and the returned G is recomputed with the full payoff. The polish and the
    best-response certificate always use the full payoff."""
    mag, sys.mag = getattr(sys, "mag", None), None
    try:
        out = _solve_equilibrium_core(sys, c, time_limit, gap, starts, verbose, debug)
    finally:
        sys.mag = mag
    if mag is not None and out.get("ok"):
        from game import state_G
        out["G"] = state_G(sys, out["phases"])
    return out


def _solve_equilibrium_core(sys, c, time_limit, gap, starts, verbose, debug):
    c = np.asarray(c, float)
    c = c / c.sum()
    k = sys.k
    WL, WB, DB = sys.Wb["L12"], sys.Wb["BCC"], sys.Dbcc
    m = Model("hea_gibbs_minlp")
    if not verbose:
        m.hideOutput()
    m.setParam("limits/time", time_limit)
    m.setParam("limits/gap", gap)

    z, N, y, a, b, g, lam, xks = {}, {}, {}, {}, {}, {}, {}, {}
    for p in sys.phases:
        bp = base(p)
        z[p] = m.addVar(f"z_{p}", vtype="B")
        N[p] = m.addVar(f"N_{p}", lb=0.0, ub=1.0)
        g[p] = m.addVar(f"g_{p}", lb=-500.0, ub=500.0)
        m.addCons(N[p] <= z[p])
        if is_l12(p):
            a[p] = [m.addVar(f"la_{p}_{i}", lb=YMIN, ub=1.0) for i in range(k)]
            b[p] = [m.addVar(f"lb_{p}_{i}", lb=YMIN, ub=1.0) for i in range(k)]
            m.addCons(quicksum(a[p]) == 1.0)
            m.addCons(quicksum(b[p]) == 1.0)
            y[p] = [0.25 * a[p][i] + 0.75 * b[p][i] for i in range(k)]
            expr = (0.25 * quicksum(a[p][i] * log(a[p][i]) for i in range(k))
                    + 0.75 * quicksum(b[p][i] * log(b[p][i]) for i in range(k))
                    + 0.25 * quicksum(WL[i, j] * a[p][i] * b[p][j]
                                      for i in range(k) for j in range(k) if i != j and WL[i, j] != 0)
                    + 0.5 * quicksum(WL[i, j] * b[p][i] * b[p][j]
                                     for i in range(k) for j in range(i + 1, k) if WL[i, j] != 0))
        elif is_lav(p):
            a[p] = [m.addVar(f"u_{p}_{i}", lb=YMIN, ub=1.0) for i in range(k)]
            b[p] = [m.addVar(f"v_{p}_{i}", lb=YMIN, ub=1.0) for i in range(k)]
            m.addCons(quicksum(a[p]) == 1.0)
            m.addCons(quicksum(b[p]) == 1.0)
            y[p] = [a[p][i] / 3.0 + 2.0 * b[p][i] / 3.0 for i in range(k)]
            expr = (quicksum(sys.GL[i, j] * a[p][i] * b[p][j] for i in range(k) for j in range(k))
                    + quicksum(a[p][i] * log(a[p][i]) for i in range(k)) / 3.0
                    + 2.0 * quicksum(b[p][i] * log(b[p][i]) for i in range(k)) / 3.0)
        elif is_bcc(p):
            a[p] = [m.addVar(f"a_{p}_{i}", lb=YMIN, ub=1.0) for i in range(k)]
            b[p] = [m.addVar(f"b_{p}_{i}", lb=YMIN, ub=1.0) for i in range(k)]
            m.addCons(quicksum(a[p]) == 1.0)
            m.addCons(quicksum(b[p]) == 1.0)
            y[p] = [0.5 * (a[p][i] + b[p][i]) for i in range(k)]
            expr = (0.5 * quicksum(a[p][i] * log(a[p][i]) + b[p][i] * log(b[p][i]) for i in range(k))
                    + 0.5 * quicksum(WB[i, j] * a[p][i] * b[p][j]
                                     for i in range(k) for j in range(k) if i != j and WB[i, j] != 0)
                    + quicksum(DB[i, j] * y[p][i] * y[p][j]
                               for i in range(k) for j in range(i + 1, k) if DB[i, j] != 0))
        else:
            yy = [m.addVar(f"y_{p}_{i}", lb=YMIN, ub=1.0) for i in range(k)]
            m.addCons(quicksum(yy) == 1.0)
            y[p] = yy
            expr = (quicksum(yy[i] * log(yy[i]) for i in range(k))
                    + quicksum(sys.Wb[bp][i, j] * yy[i] * yy[j]
                               for i in range(k) for j in range(i + 1, k) if sys.Wb[bp][i, j] != 0))
        if bp in sys.G0:
            expr = expr + quicksum(y[p][i] * sys.G0[bp][i] for i in range(k))
        lam[p], xks[p] = [], None
        if bp in sys.curve:
            zbar = quicksum(y[p][i] * sys.z[i] for i in range(k))
            E, lam[p], xks[p] = _sos2_energy(m, p, sys, zbar)
            expr = expr + E - quicksum(y[p][i] * sys.curve[bp][2][i] for i in range(k))
        m.addCons(g[p] >= expr)

    for i in range(k):
        m.addCons(quicksum(N[p] * y[p][i] for p in sys.phases) == c[i])
    m.addCons(quicksum(z.values()) <= k)
    if "FCC#2" in N:
        m.addCons(N["FCC"] >= N["FCC#2"])
    if "BCC#2" in N:
        m.addCons(N["BCC"] >= N["BCC#2"])

    obj = m.addVar("obj", lb=-1e4, ub=1e4)
    m.addCons(obj >= quicksum(N[p] * g[p] for p in sys.phases))
    m.setObjective(obj, "minimize")

    # ---- complete starting solutions ----
    n_acc = 0
    all_starts = [{p: (1.0, c, None)} for p in sys.phases if "#" not in p] + list(starts)
    for st in all_starts:
        st = dict(st)
        for bp in ("FCC", "BCC"):          # canonical order for the symmetry-breaking constraint
            p2 = bp + "#2"
            if p2 in st and st[p2][0] > st.get(bp, (0.0, None, None))[0]:
                if bp in st:
                    st[bp], st[p2] = st[p2], st[bp]
                else:
                    st[bp] = st.pop(p2)
            if p2 in st and p2 not in z:  # copy not in this model: cannot represent the start
                st = None
                break
        if st is None or any(q not in z for q in st):
            continue
        s = m.createSol()
        tot = 0.0
        for q in sys.phases:
            n_q, y_q, eta_q = st.get(q, (0.0, c, None))
            y_q = np.clip(np.asarray(y_q, float), YMIN, 1); y_q /= y_q.sum()
            m.setSolVal(s, z[q], 1.0 if n_q > 0 else 0.0)
            m.setSolVal(s, N[q], n_q)
            if is_l12(q):
                e = np.zeros(k) if eta_q is None else fix_l12_batch(y_q[None], np.asarray(eta_q, float)[None])[0]
                av, bv = y_q + 3 * e, y_q - e      # a/4 + 3b/4 == y_q: mass balance kept
                for i in range(k):
                    m.setSolVal(s, a[q][i], av[i]); m.setSolVal(s, b[q][i], bv[i])
                gq = sys.g_l12(av, bv)
                yq_eff = y_q
            elif is_lav(q):
                dd = np.zeros(k) if eta_q is None else fix_lav_batch(y_q[None], np.asarray(eta_q, float)[None])[0]
                uv, vv = y_q + 2 * dd, y_q - dd     # u/3 + 2v/3 == y_q: mass balance kept
                for i in range(k):
                    m.setSolVal(s, a[q][i], uv[i]); m.setSolVal(s, b[q][i], vv[i])
                gq = sys.g_lav(uv, vv)
                yq_eff = y_q
            elif is_bcc(q):
                e = np.zeros(k) if eta_q is None else fix_eta_batch(y_q[None], np.asarray(eta_q, float)[None])[0]
                av, bv = y_q + e, y_q - e          # sum to 1 exactly, (a+b)/2 == y_q: mass balance kept
                for i in range(k):
                    m.setSolVal(s, a[q][i], av[i]); m.setSolVal(s, b[q][i], bv[i])
                gq = sys.g_bcc_ab(av, bv)
                yq_eff = 0.5 * (av + bv)
            else:
                for i in range(k):
                    m.setSolVal(s, y[q][i], y_q[i])
                gq = sys.g_dis(base(q), y_q)
                yq_eff = y_q
            if lam[q]:
                lv = _lam_values(xks[q], yq_eff @ sys.z)
                for j, v in enumerate(lam[q]):
                    m.setSolVal(s, v, lv[j])
            m.setSolVal(s, g[q], gq + 1e-9)
            tot += n_q * gq
        m.setSolVal(s, obj, tot + 1e-8)
        if debug:
            print("start feasible:", m.checkSol(s, printreason=True, completely=True))
        n_acc += int(bool(m.addSol(s, free=True)))

    m.optimize()
    status = m.getStatus()
    if m.getNSols() == 0:
        return dict(ok=False, status=status)
    sol = m.getBestSol()
    out = dict(ok=True, status=status, G=m.getSolVal(sol, obj), gap=m.getGap(), phases={},
               starts_given=len(all_starts), starts_accepted=n_acc)
    for p in sys.phases:
        n = m.getSolVal(sol, N[p])
        if n < 1e-5:
            continue
        if is_l12(p):
            av = np.array([m.getSolVal(sol, v) for v in a[p]])
            bv = np.array([m.getSolVal(sol, v) for v in b[p]])
            yv, eta = 0.25 * av + 0.75 * bv, (av - bv) / 4.0
        elif is_lav(p):
            uv = np.array([m.getSolVal(sol, v) for v in a[p]])
            vv = np.array([m.getSolVal(sol, v) for v in b[p]])
            yv, eta = uv / 3.0 + 2.0 * vv / 3.0, (uv - vv) / 3.0
        elif is_bcc(p):
            av = np.array([m.getSolVal(sol, v) for v in a[p]])
            bv = np.array([m.getSolVal(sol, v) for v in b[p]])
            yv, eta = 0.5 * (av + bv), 0.5 * (av - bv)
        else:
            yv = np.array([m.getSolVal(sol, v) for v in y[p]])
            eta = None
        out["phases"][p] = dict(N=n, y=yv / yv.sum(), eta=eta)
    return out


KINK_PIN_TOL = 0.05   # only adds candidate polishes; the lowest-G one is kept


def _near_kinks(sys, state):
    """{phase: breakpoint} for phases whose mean valence is within KINK_PIN_TOL of an interior breakpoint."""
    pins = {}
    for p, (n, y, e) in state.items():
        b = base(p)
        if b not in sys.curve:
            continue
        xs = sys.curve[b][0][1:-1]
        zb = float(np.asarray(y) @ sys.z)
        j = int(np.argmin(np.abs(xs - zb)))
        if abs(xs[j] - zb) < KINK_PIN_TOL:
            pins[p] = float(xs[j])
    return pins


def local_polish(sys: AlloySystem, c, state, maxiter=300):
    """Continuous local refinement with an active-set treatment of the piecewise-linear kinks.

    1. Smooth SLSQP polish (_polish).
    2. Phases whose mean valence sits within KINK_PIN_TOL of a breakpoint are
       pinned to that breakpoint (constraint zbar = x_k). On that manifold the
       structural energy is smooth, so SLSQP can move along the kink. This is
       the standard active-set step for piecewise-linear terms; SLSQP alone
       stalls at kinks.
    The lower-G result is returned.
    """
    from game import state_G
    import itertools
    best, best_G = None, np.inf
    cand = [_polish(sys, c, state, {}, maxiter)]
    for st in [state] + [x for x in cand if x]:
        pins = _near_kinks(sys, st)
        if not pins:
            continue
        cand.append(_polish(sys, c, st, {p: ("kink", xk) for p, xk in pins.items()}, maxiter))
        # segment-wise: each kinked phase on its left or right linear segment (zbar bounded to it).
        # Exact for the piecewise-linear term: the optimum lies on one of these smooth pieces.
        opts = []
        for p, xk in pins.items():
            xs = sys.curve[base(p)][0]
            j = int(np.argmin(np.abs(xs - xk)))
            opts.append([(p, ("seg", jj)) for jj in (j - 1, j) if 0 <= jj < len(xs) - 1])
        for combo in itertools.product(*opts):
            cand.append(_polish(sys, c, st, dict(combo), maxiter))
    for x in cand:
        if not x:
            continue
        g = state_G(sys, {p: dict(N=v[0], y=v[1], eta=v[2]) for p, v in x.items()})
        if g < best_G:
            best, best_G = x, g
    return best


def _polish(sys: AlloySystem, c, state, pins, maxiter=300):
    """Continuous local refinement of a state {phase: (N, y, eta)} with its phase support fixed.

    SLSQP on (N_p, y_p) for disordered phases and (N_p, a_p, b_p) for BCC,
    with analytic gradients. Equality constraints: each sublattice/phase
    composition sums to 1, and mass balance (sum_p N_p y_p = c). A phase
    may shrink to N = 0, so this also handles the mutant-invasion step.
    pins: {phase: x_k} adds the constraint zbar_p = x_k. On it the structural
    term is E(x_k) - y.E_i, which is smooth.
    """
    from scipy.optimize import minimize
    c = np.asarray(c, float) / np.sum(c)
    k = sys.k
    WL, WB, DB = sys.Wb["L12"], sys.Wb["BCC"], sys.Dbcc
    P = [p for p in state]
    layout, x0, lb, ub = [], [], [], []
    for p in P:
        n_p, y_p, e_p = state[p]
        y_p = np.clip(np.asarray(y_p, float), 1e-12, 1); y_p /= y_p.sum()
        start = len(x0)
        x0.append(n_p); lb.append(0.0); ub.append(1.0)
        if is_l12(p):
            e_ = np.zeros(k) if e_p is None else fix_l12_batch(y_p[None], np.asarray(e_p, float)[None])[0]
            x0 += list(y_p + 3 * e_) + list(y_p - e_)
            lb += [1e-14] * 2 * k; ub += [1.0] * 2 * k
        elif is_lav(p):
            d_ = np.zeros(k) if e_p is None else fix_lav_batch(y_p[None], np.asarray(e_p, float)[None])[0]
            x0 += list(y_p + 2 * d_) + list(y_p - d_)
            lb += [1e-14] * 2 * k; ub += [1.0] * 2 * k
        elif is_bcc(p):
            e = np.zeros(k) if e_p is None else fix_eta_batch(y_p[None], np.asarray(e_p, float)[None])[0]
            x0 += list(y_p + e) + list(y_p - e)
            lb += [1e-14] * 2 * k; ub += [1.0] * 2 * k
        else:
            x0 += list(y_p)
            lb += [1e-14] * k; ub += [1.0] * k
        layout.append((p, start))
    x0 = np.array(x0)

    def unpack(x):
        out = []
        for p, s in layout:
            n = x[s]
            if has_order(p):
                a, b = x[s + 1:s + 1 + k], x[s + 1 + k:s + 1 + 2 * k]
                out.append((p, s, n, a, b))
            else:
                out.append((p, s, n, x[s + 1:s + 1 + k], None))
        return out

    def struct(p, y):
        sv, ds = struct_only(p, y)
        if p in pins and sys.mag is not None:      # _struct (unpinned path) already includes it
            mv, md = sys.mag.g(base(p), y)
            sv, ds = sv + mv, ds + md
        return sv, ds

    def struct_only(p, y):
        if p in pins:
            xs, es, e_i = sys.curve[base(p)]
            kind, v = pins[p]
            if kind == "kink":            # on the kink manifold: E(x_k) is constant
                return float(np.interp(v, xs, es)) - y @ e_i, -e_i
            j = v                         # one linear segment, extended smoothly
            slope = (es[j + 1] - es[j]) / (xs[j + 1] - xs[j])
            zb = y @ sys.z
            return es[j] + slope * (zb - xs[j]) - y @ e_i, slope * sys.z - e_i
        return sys._struct(base(p), y)

    def fg(x):
        G, grad = 0.0, np.zeros_like(x)
        for p, s, n, a, b in unpack(x):
            if b is None:
                y = np.clip(a, 1e-300, 1)
                sv, ds = struct(p, y)
                Wy = sys.Wb[base(p)] @ y
                g = y @ sys.G0[base(p)] + y @ np.log(y) + 0.5 * y @ Wy + sv
                dg = sys.G0[base(p)] + np.log(y) + 1 + Wy + ds
                G += n * g; grad[s] = g; grad[s + 1:s + 1 + k] = n * dg
            elif is_l12(p):
                a_, b_ = np.clip(a, 1e-300, 1), np.clip(b, 1e-300, 1)
                y = 0.25 * a_ + 0.75 * b_
                sv, ds = struct(p, y)
                G0 = sys.G0["L12"]
                g = (y @ G0 + 0.25 * (a_ @ np.log(a_)) + 0.75 * (b_ @ np.log(b_))
                     + 0.25 * a_ @ WL @ b_ + 0.25 * b_ @ WL @ b_ + sv)
                da = 0.25 * (G0 + np.log(a_) + 1 + WL @ b_ + ds)
                db = 0.75 * (G0 + np.log(b_) + 1 + ds) + 0.25 * WL @ a_ + 0.5 * WL @ b_
                G += n * g; grad[s] = g
                grad[s + 1:s + 1 + k] = n * da; grad[s + 1 + k:s + 1 + 2 * k] = n * db
            elif is_lav(p):
                u_, v_ = np.clip(a, 1e-300, 1), np.clip(b, 1e-300, 1)
                g = sys.g_lav(u_, v_)
                gu, gv = sys._lav_dgdu_dgdv(u_, v_)
                G += n * g; grad[s] = g
                grad[s + 1:s + 1 + k] = n * gu; grad[s + 1 + k:s + 1 + 2 * k] = n * gv
            else:
                a_, b_ = np.clip(a, 1e-300, 1), np.clip(b, 1e-300, 1)
                y = 0.5 * (a_ + b_)
                sv, ds = struct(p, y)
                Dy = DB @ y
                g = (y @ sys.G0["BCC"] + 0.5 * (a_ @ np.log(a_) + b_ @ np.log(b_)) + 0.5 * a_ @ WB @ b_
                     + 0.5 * y @ Dy + sv)
                da = 0.5 * (sys.G0["BCC"] + np.log(a_) + 1 + WB @ b_ + Dy + ds)
                db = 0.5 * (sys.G0["BCC"] + np.log(b_) + 1 + WB @ a_ + Dy + ds)
                G += n * g; grad[s] = g
                grad[s + 1:s + 1 + k] = n * da; grad[s + 1 + k:s + 1 + 2 * k] = n * db
        return G, grad

    cons = []
    for p, s in layout:
        if has_order(p):
            for off in (1, 1 + k):
                idx = np.arange(s + off, s + off + k)
                cons.append(dict(type="eq", fun=lambda x, idx=idx: x[idx].sum() - 1.0,
                                 jac=lambda x, idx=idx: np.bincount(idx, minlength=len(x0)).astype(float)))
        else:
            idx = np.arange(s + 1, s + 1 + k)
            cons.append(dict(type="eq", fun=lambda x, idx=idx: x[idx].sum() - 1.0,
                             jac=lambda x, idx=idx: np.bincount(idx, minlength=len(x0)).astype(float)))

    def mb(x):
        r = -c.copy()
        for p, s, n, a, b in unpack(x):
            wa, wb = (1.0 / 3.0, 2.0 / 3.0) if is_lav(p) else ((0.25, 0.75) if is_l12(p) else (0.5, 0.5))
            r += n * (a if b is None else wa * a + wb * b)
        return r

    def mb_jac(x):
        J = np.zeros((k, len(x)))
        for p, s, n, a, b in unpack(x):
            wa, wb = (1.0 / 3.0, 2.0 / 3.0) if is_lav(p) else ((0.25, 0.75) if is_l12(p) else (0.5, 0.5))
            y = a if b is None else wa * a + wb * b
            J[:, s] = y
            if b is None:
                J[np.arange(k), s + 1 + np.arange(k)] = n
            else:
                J[np.arange(k), s + 1 + np.arange(k)] = wa * n
                J[np.arange(k), s + 1 + k + np.arange(k)] = wb * n
        return J
    cons.append(dict(type="eq", fun=mb, jac=mb_jac))

    for p, s in layout:                  # kink pins (zbar = x_k) or segment bounds (x_j <= zbar <= x_j+1)
        if p not in pins:
            continue
        if is_bcc(p) or is_l12(p):
            wa_, wb_ = (0.25, 0.75) if is_l12(p) else (0.5, 0.5)
            idx = np.r_[np.arange(s + 1, s + 1 + k), np.arange(s + 1 + k, s + 1 + 2 * k)]
            coef = np.r_[wa_ * sys.z, wb_ * sys.z]
        else:
            idx, coef = np.arange(s + 1, s + 1 + k), sys.z.copy()

        def zj(x, idx=idx, coef=coef, sign=1.0):
            J = np.zeros(len(x)); J[idx] = sign * coef; return J
        kind, v = pins[p]
        if kind == "kink":
            cons.append(dict(type="eq", fun=lambda x, idx=idx, coef=coef, xk=v: x[idx] @ coef - xk, jac=zj))
        else:
            xs = sys.curve[base(p)][0]
            lo_, hi_ = float(xs[v]), float(xs[v + 1])
            cons.append(dict(type="ineq", fun=lambda x, idx=idx, coef=coef, lo_=lo_: x[idx] @ coef - lo_, jac=zj))
            cons.append(dict(type="ineq", fun=lambda x, idx=idx, coef=coef, hi_=hi_: hi_ - x[idx] @ coef,
                             jac=lambda x, idx=idx, coef=coef: zj(x, idx, coef, -1.0)))

    r = minimize(fg, x0, jac=True, method="SLSQP", bounds=list(zip(lb, ub)), constraints=cons,
                 options=dict(maxiter=maxiter, ftol=1e-12))
    x = r.x
    if not (np.max(np.abs(mb(x))) < 1e-7):
        return None
    out = {}
    for p, s, n, a, b in unpack(x):
        if n < 1e-9:
            continue
        if b is None:
            y = np.clip(a, 1e-12, 1); out[p] = (float(n), y / y.sum(), None)
        elif is_l12(p):
            a_, b_ = np.clip(a, 1e-12, 1), np.clip(b, 1e-12, 1)
            a_ /= a_.sum(); b_ /= b_.sum()
            out[p] = (float(n), 0.25 * a_ + 0.75 * b_, (a_ - b_) / 4.0)
        elif is_lav(p):
            u_, v_ = np.clip(a, 1e-12, 1), np.clip(b, 1e-12, 1)
            u_ /= u_.sum(); v_ /= v_.sum()
            out[p] = (float(n), u_ / 3.0 + 2.0 * v_ / 3.0, (u_ - v_) / 3.0)
        else:
            a_, b_ = np.clip(a, 1e-12, 1), np.clip(b, 1e-12, 1)
            a_ /= a_.sum(); b_ /= b_.sum()
            out[p] = (float(n), 0.5 * (a_ + b_), 0.5 * (a_ - b_))
    return out


def _mutant_state(prev, slot, y_inv, eta_inv, eps):
    """Exactly mass-balanced state: take eps*y_inv out of the largest phase and put it in `slot`."""
    host = max(prev, key=lambda p: prev[p][0])
    n_h, y_h, e_h = prev[host]
    y_inv = np.asarray(y_inv, float)
    eps = min(eps, 0.9 * float(np.min(n_h * np.asarray(y_h) / np.maximum(y_inv, 1e-300))))
    if eps <= 1e-9:
        return None
    rest = n_h * np.asarray(y_h) - eps * y_inv
    st = dict(prev)
    st[host] = (n_h - eps, rest / rest.sum(), e_h)
    st[slot] = (eps, y_inv, eta_inv)
    return st


def solve_game_equilibrium(sys_factory, c, time_limit=5.0, max_rounds=6, tol_df=-1e-3, tol_mu=1e-3,
                           replicator_fallback=True, n_rep=8, rep_steps=3000, mutant_eps=0.02):
    """MINLP + best-response (invasion) loop. sys_factory(phases) -> AlloySystem.

    Round 0: MINLP from the single-phase starts.
    Each later round: every phase that can invade the current solution is
    seeded as a small mutant population. The replicator (a descent flow of
    G) carries it to a nearby equilibrium, which is then given to the MINLP
    as an exactly mass-balanced start, on the full phase set including the
    #2 copies.
    From round 1, once: replicator end states from random interior starts
    are also added. These cover three-phase states and miscibility gaps.
    The result is certified only if no phase can invade (Nash). If the
    replicator was used, the result also records whether the MINLP G is <=
    every replicator equilibrium's G.
    """
    from game import invaders, replicator_run, reference_mus
    phases = [p for p in sys_factory(None).phases if "#" not in p]
    starts = []
    hist = []
    rep_G = None
    for rnd in range(max_rounds):
        sys = sys_factory(phases)
        sol = solve_equilibrium(sys, c, time_limit=time_limit, starts=starts)
        if not sol["ok"]:
            return sol, sys, hist
        # continuous polish of the MINLP solution (same support) before certifying it
        pol = local_polish(sys, c, {p: (d["N"], d["y"], d["eta"]) for p, d in sol["phases"].items()})
        if pol:
            from game import state_G
            pol_ph = {p: dict(N=v[0], y=v[1], eta=v[2]) for p, v in pol.items()}
            g_pol = state_G(sys, pol_ph)
            if g_pol < sol["G"]:
                sol["phases"], sol["G"] = pol_ph, g_pol
        inv = invaders(sys, sol, tol_df=tol_df)
        # equal-payoff condition (rest point): every element's mu equal across the phases it uses
        spread = min(s for _, s in reference_mus(sys, sol["phases"]))
        sol["payoff_spread"] = spread
        hist.append(dict(round=rnd, G=sol["G"], n_invaders=len(inv), spread=spread))
        if not inv and spread < tol_mu:
            sol["certified_nash"] = True
            sol["rounds"] = rnd + 1
            sol["replicator_G_min"] = rep_G
            sol["below_all_replicator"] = None if rep_G is None else bool(sol["G"] <= rep_G + 1e-6)
            return sol, sys, hist
        prev = {p: (d["N"], d["y"], d["eta"]) for p, d in sol["phases"].items()}
        phases = list(sys_factory(None).phases)                  # full set incl. #2 copies
        sys_full = sys_factory(phases)
        # Mutant invasion: seed a small amount of each invader into the current equilibrium and
        # let the replicator (a descent flow of the potential G) carry it to a nearby equilibrium.
        cands = [prev]
        for ph, df, yv, eta_v in inv:
            slot = next((q for q in (ph, ph + "#2") if q in phases and q not in prev), None)
            if slot is None:
                continue
            st = _mutant_state(prev, slot, yv, eta_v, mutant_eps)
            if st is not None:
                cands.append(st)
        if replicator_fallback and rnd >= 1 and rep_G is None:   # random-start replicator states, once
            states = replicator_run(sys_full, c, n_starts=n_rep, steps=rep_steps, seed=rnd)
            rep_G = min(s["G"] for s in states)
            cands += [{p: (d["N"], d["y"], d["eta"]) for p, d in s["phases"].items()} for s in states]
        # continuous local polish of every candidate (support fixed, phases may vanish)
        starts = [prev]
        for st in cands:
            pol = local_polish(sys_full, c, st)
            if pol:
                starts.append(pol)
    sol["certified_nash"] = False
    sol["rounds"] = max_rounds
    sol["replicator_G_min"] = rep_G
    sol["below_all_replicator"] = None if rep_G is None else bool(sol["G"] <= rep_G + 1e-6)
    return sol, sys, hist
