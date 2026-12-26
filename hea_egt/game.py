"""Evolutionary-game layer on top of the thermodynamic payoffs.

- classify(): turns a state (phase amounts and compositions) into a phase
  constitution such as FCC, BCC, B2 or FCC+BCC.
- nash_check(): checks the replicator rest-point conditions on the MINLP
  solution. Payoffs (-mu) are equal across the phases an element uses, and
  no absent phase can invade.
- ess_margin(): invasion margin of a target pure profile (the whole alloy in
  one phase). It is the tangent-plane driving force of the best competing
  phase, in units of RT. A value > 0 means the target is an ESS (strict
  Nash) and no new phase can nucleate.
- replicator_validate(): multi-start replicator dynamics from random
  interior profiles, vectorised over the starts. It is the paper's
  validation step.
"""
import numpy as np

from thermo import AlloySystem, base, is_bcc, is_lav, is_l12, fix_eta_batch, fix_lav_batch, fix_l12_batch

ORDER_TOL = 0.05     # |a-b| above this => B2 (ordered) rather than A2
MERGE_TOL = 0.03     # copies of one phase with compositions this close are the same phase
MIN_PHASE = 1e-3


def label(phase, eta):
    if is_l12(phase):     # a - b = 4 e; disordered L1_2 is plain FCC
        return "L12" if (eta is not None and 4 * np.max(np.abs(eta)) > ORDER_TOL) else "FCC"
    if is_lav(phase):
        return "LAV"
    if is_bcc(phase):
        return "B2" if (eta is not None and 2 * np.max(np.abs(eta)) > ORDER_TOL) else "BCC"
    return base(phase)


def classify(phases):
    """phases: {name: dict(N, y, eta)} -> list of (label, fraction, y) after merging copies."""
    items = [(label(p, d.get("eta")), d["N"], np.asarray(d["y"])) for p, d in phases.items() if d["N"] > MIN_PHASE]
    merged = []
    for lab, n, y in sorted(items, key=lambda t: -t[1]):
        for m in merged:
            if m[0] == lab and np.max(np.abs(m[2] - y)) < MERGE_TOL:
                m[1] += n
                break
        else:
            merged.append([lab, n, y])
    tot = sum(m[1] for m in merged) or 1.0
    return [(m[0], m[1] / tot, m[2]) for m in merged]


def constitution(cls):
    return "+".join(sorted({c[0] for c in cls}, key=lambda s: ["FCC", "L12", "BCC", "B2", "HCP", "LAV", "LIQ"].index(s)))


def phase_score(cls, target):
    """Single-phase target: largest single target phase. Multi-phase target: total in target set."""
    if len(target) == 1:
        return max([f for lab, f, _ in cls if lab == target[0]], default=0.0)
    return sum(f for lab, f, _ in cls if lab in target)


def reference_mus(sys: AlloySystem, phases, n_grid=5):
    """Candidate equilibrium chemical potentials (payoff = -mu) of a state, with their payoff spread.

    Where a phase sits on a kink of the piecewise-linear structural curve, its mu
    is any point of the segment [mu_right, mu_left] (the subgradient). The
    common mu and each kinked phase's subgradient parameter t_p in [0,1] are
    found jointly by bounded linear least squares. With a single kinked phase,
    the whole segment is also returned as candidates.
    Returns a list of (mu_ref, spread)."""
    from scipy.optimize import lsq_linear
    ranges = [sys.mu_range(p, d["y"], d.get("eta")) for p, d in phases.items()]
    kinked = [(mr, ml - mr) for mr, ml in ranges if not np.allclose(mr, ml)]
    smooth = [mr for mr, ml in ranges if np.allclose(mr, ml)]
    k = sys.k
    if not kinked:
        mus = np.array(smooth)
        return [(mus.mean(0), float(np.max(mus.max(0) - mus.min(0))) if len(mus) > 1 else 0.0)]
    # joint bounded least squares over x = [t_1..t_m (in [0,1]), mu_1..mu_k (free)]:
    #   minimise sum_p || mr_p + t_p v_p - mu ||^2   (smooth phases have v_p = 0)
    items = [(mr, np.zeros(k)) for mr in smooth] + kinked
    m = len(kinked)
    rows, rhs = [], []
    for j, (mr, v) in enumerate(items):
        for i in range(k):
            row = np.zeros(m + k)
            jj = j - len(smooth)
            if jj >= 0:
                row[jj] = v[i]
            row[m + i] = -1.0
            rows.append(row); rhs.append(-mr[i])
    A, b = np.array(rows), np.array(rhs)
    lb = np.r_[np.zeros(m), np.full(k, -np.inf)]
    ub = np.r_[np.ones(m), np.full(k, np.inf)]
    sol = lsq_linear(A, b, bounds=(lb, ub))
    t, mu = sol.x[:m], sol.x[m:]
    mus = np.array([mr for mr in smooth] + [mr + tj * v for tj, (mr, v) in zip(t, kinked)])
    spread = float(np.max(mus.max(0) - mus.min(0))) if len(mus) > 1 else 0.0
    out = [(mu, spread)]
    if len(mus) == 1:   # a single kinked phase: every point of its subgradient is a valid mu
        mr0, v0 = kinked[0]
        out += [(mr0 + tt * v0, 0.0) for tt in np.linspace(0, 1, n_grid)]
    return out


def nash_check(sys: AlloySystem, sol, tol_mu=1e-2, tol_df=-1e-3):
    """Replicator rest-point conditions on the MINLP equilibrium (subgradient-aware)."""
    pres = sol["phases"]
    absent = sorted({base(p) for p in sys.phases} - {base(p) for p in pres})
    best = None
    for mu_ref, spread in reference_mus(sys, pres):
        dfs = [sys.driving_force(ph, mu_ref)[0] for ph in absent]
        min_df = min(dfs) if dfs else np.inf
        if best is None or (spread < tol_mu, min_df) > (best[0] < tol_mu, best[1]):
            best = (spread, min_df)
    spread, min_df = best
    return dict(equal_payoff=spread < tol_mu, payoff_spread=spread,
                no_invader=min_df > tol_df, min_driving_force=float(min_df), ok=(spread < tol_mu and min_df > tol_df))


def invaders(sys: AlloySystem, sol, tol_df=-1e-3):
    """Strategies (phases) that can invade the MINLP profile: [(base, driving_force, y_opt, eta_opt)].
    With kinked phases, the candidate mu (from the subgradient) with the fewest/weakest invaders is used."""
    pres = sol["phases"]
    bases = sorted({base(p) for p in sys.phases} | {"LIQ", "FCC", "HCP", "BCC"} & set(sys.G0))
    best = None
    for mu_ref, spread in reference_mus(sys, pres):
        out = []
        for ph in bases:
            df, y = sys.driving_force(ph, mu_ref)
            eta = sys._last_eta
            if df >= tol_df:
                continue
            same = [d["y"] for p, d in pres.items() if base(p) == ph]
            if same and min(np.max(np.abs(y - s)) for s in same) < MERGE_TOL:
                continue            # the present phase itself (numerical noise), not a new invader
            out.append((ph, df, y, eta))
        score = (len(out), min([o[1] for o in out], default=0.0))
        if best is None or score[0] < best[0][0] or (score[0] == best[0][0] and score[1] > best[0][1]):
            best = (score, out)
        if not out:
            break
    return sorted(best[1], key=lambda t: t[1])


def ess_margin(sys: AlloySystem, c, target):
    """Invasion margin (/RT) of the pure profile 'every element in target[0]'."""
    c = np.asarray(c, float) / np.sum(c)
    tp = target[0]
    phase_name = tp if tp != "B2" else "BCC"
    mu_ref = sys.mu(phase_name, c)
    margins = []
    for ph in sorted({base(p) for p in sys.phases}):
        if ph == base(phase_name):
            # same phase, other composition: miscibility gap / decomposition
            df, y = sys.driving_force(ph, mu_ref)
            if df < -1e-4 and np.max(np.abs(y - c)) > MERGE_TOL:
                margins.append(df)
            continue
        margins.append(sys.driving_force(ph, mu_ref)[0])
    return float(min(margins))


# ------------------------------------------------------------------ replicator
def _mu_batch(sys, p, y, eta):
    """Vectorised chemical potentials, y: (S,k), eta: (S,k) or None -> (S,k)."""
    y = np.clip(y, 1e-300, 1)
    if is_l12(p):
        a = np.clip(y + 3 * eta, 1e-300, 1); b = np.clip(y - eta, 1e-300, 1)
        G0 = sys.G0["L12"]
        s, ds = sys._struct_batch("L12", 0.25 * a + 0.75 * b)
        WL = sys.Wb["L12"]
        d = G0 + 0.25 * np.log(a) + 0.75 * np.log(b) + 1 + 0.25 * a @ WL + 0.75 * b @ WL + ds
        g = ((0.25 * a + 0.75 * b) @ G0 + 0.25 * np.sum(a * np.log(a), 1) + 0.75 * np.sum(b * np.log(b), 1)
             + 0.25 * np.sum(a * (b @ WL), 1) + 0.25 * np.sum(b * (b @ WL), 1) + s)
        return g[:, None] + d - np.sum(y * d, 1, keepdims=True)
    if is_lav(p):
        uu = np.clip(y + 2 * eta, 1e-300, 1); vv = np.clip(y - eta, 1e-300, 1)
        g = np.sum(uu * (vv @ sys.GL.T), 1) + np.sum(uu * np.log(uu), 1) / 3.0 + 2.0 * np.sum(vv * np.log(vv), 1) / 3.0
        d = vv @ sys.GL.T + (np.log(uu) + 1) / 3.0 + uu @ sys.GL + 2.0 * (np.log(vv) + 1) / 3.0
        return g[:, None] + d - np.sum(y * d, 1, keepdims=True)
    if is_bcc(p):
        a = np.clip(y + eta, 1e-300, 1); b = np.clip(y - eta, 1e-300, 1)
        G0 = sys.G0["BCC"]
        s, ds = sys._struct_batch("BCC", 0.5 * (a + b))
        yb = 0.5 * (a + b)
        Dy = yb @ sys.Dbcc
        d = G0 + 0.5 * (np.log(a) + np.log(b)) + 0.5 * (a + b) @ sys.Wb["BCC"] + Dy + ds
        g = (yb @ G0 + 0.5 * np.sum(a * np.log(a) + b * np.log(b), 1)
             + 0.5 * np.sum(a * (b @ sys.Wb["BCC"]), 1) + 0.5 * np.sum(yb * Dy, 1) + s)
    else:
        G0 = sys.G0[base(p)]
        s, ds = sys._struct_batch(base(p), y)
        Wy = y @ sys.Wb[base(p)]
        d = G0 + np.log(y) + Wy + ds
        g = y @ G0 + np.sum(y * np.log(y), 1) + 0.5 * np.sum(y * Wy, 1) + s
    return g[:, None] + d - np.sum(y * d, 1, keepdims=True)


def replicator_validate(sys: AlloySystem, c, target, n_starts=20, steps=4000, dt=0.25,
                        kappa=0.5, seed=0, require_single=True):
    """Exponential (multiplicative-weights) replicator from random interior profiles.

    State x[s,i,p]: share of element i's atoms playing phase p. BCC order
    parameters relax by gradient flow at the same time. A start counts as
    converged if the final constitution matches the target.
    """
    states = replicator_run(sys, c, n_starts=n_starts, steps=steps, dt=dt, kappa=kappa, seed=seed)
    results = []
    for st in states:
        cls = classify(st["phases"])
        ps = phase_score(cls, target)
        ok = ps > 0.98 and (len(cls) == 1 or not require_single or len(target) > 1)
        results.append(dict(constitution=constitution(cls), score=ps, converged=bool(ok)))
    n_ok = sum(r["converged"] for r in results)
    return dict(n_starts=n_starts, n_converged=n_ok, rate=n_ok / n_starts, all_converged=(n_ok == n_starts),
                outcomes=[r["constitution"] for r in results], G=[st["G"] for st in states])


def state_G(sys, phases):
    """Total Gibbs energy (/RT per mole of atoms) of a state {phase: dict(N, y, eta)}."""
    tot = 0.0
    for p, d in phases.items():
        y = np.asarray(d["y"])
        if is_l12(p):
            e = np.zeros_like(y) if d.get("eta") is None else fix_l12_batch(y[None], np.asarray(d["eta"])[None])[0]
            tot += d["N"] * sys.g_l12(y + 3 * e, y - e)
        elif is_lav(p):
            e = np.zeros_like(y) if d.get("eta") is None else fix_lav_batch(y[None], np.asarray(d["eta"])[None])[0]
            tot += d["N"] * sys.g_lav(y + 2 * e, y - e)
        elif is_bcc(p):
            e = np.zeros_like(y) if d.get("eta") is None else fix_eta_batch(y[None], np.asarray(d["eta"])[None])[0]
            tot += d["N"] * sys.g_bcc_ab(y + e, y - e)
        else:
            tot += d["N"] * sys.g_dis(base(p), y)
    return float(tot)


def replicator_run(sys: AlloySystem, c, n_starts=20, steps=4000, dt=0.25, kappa=0.5, seed=0, keep=1e-7,
                   init_states=None):
    """Multi-start exponential replicator. Returns the end states (all phases with N > keep) and their G.
    init_states: optional list of {phase: (N, y, eta)} to start from instead of random interior profiles."""
    rng = np.random.default_rng(seed)
    c = np.asarray(c, float) / np.sum(c)
    P = sys.phases
    k = sys.k
    if init_states is None:
        S = n_starts
        x = rng.dirichlet(np.ones(len(P)), size=(S, k))          # (S,k,P)
        eta = {p: 0.3 * rng.uniform(-1, 1, (S, k)) for p in P if is_bcc(p)}
        eta.update({p: 0.2 * rng.uniform(-1, 1, (S, k)) for p in P if is_lav(p) or is_l12(p)})
        for p in eta:
            eta[p] -= eta[p].mean(1, keepdims=True)
    else:
        # start from given states {phase: (N, y, eta)}: x[i,p] = N_p y_p,i / c_i
        S = len(init_states)
        x = np.full((S, k, len(P)), 1e-10)
        eta = {p: np.zeros((S, k)) for p in P if is_bcc(p) or is_lav(p) or is_l12(p)}
        for s, st in enumerate(init_states):
            for j, p in enumerate(P):
                if p in st:
                    n_p, y_p, e_p = st[p]
                    x[s, :, j] += n_p * np.asarray(y_p) / c
                    if p in eta and e_p is not None:
                        eta[p][s] = e_p
        x /= x.sum(2, keepdims=True)

    for t in range(steps):
        n = c[None, :, None] * x                              # (S,k,P)
        Np = n.sum(1)                                         # (S,P)
        u = np.empty_like(x)
        for j, p in enumerate(P):
            y = n[:, :, j] / np.maximum(Np[:, j:j + 1], 1e-300)
            if is_l12(p):
                e = fix_l12_batch(y, eta[p])
                a, b = y + 3 * e, y - e
                # dg/de along a = y+3e, b = y-e: (3/4)(ln a - ln b) - W e   (projected to sum e = 0)
                grad = 0.75 * (np.log(np.clip(a, 1e-300, 1)) - np.log(np.clip(b, 1e-300, 1))) - e @ sys.Wb["L12"]
                grad -= grad.mean(1, keepdims=True)
                eta[p] = fix_l12_batch(y, e - kappa * dt * grad * y / 3.0)
                u[:, :, j] = -_mu_batch(sys, p, y, eta[p])
            elif is_lav(p):
                dd = fix_lav_batch(y, eta[p])
                uu = np.clip(y + 2 * dd, 1e-300, 1); vv = np.clip(y - dd, 1e-300, 1)
                gu = vv @ sys.GL.T + np.log(uu) / 3.0
                gv = uu @ sys.GL + 2.0 * np.log(vv) / 3.0
                grad = 2 * gu - gv
                grad -= grad.mean(1, keepdims=True)
                eta[p] = fix_lav_batch(y, dd - kappa * dt * grad * y / 3.0)
                u[:, :, j] = -_mu_batch(sys, p, y, eta[p])
            elif is_bcc(p):
                e = fix_eta_batch(y, eta[p])
                a, b = y + e, y - e
                grad = 0.5 * (np.log(np.clip(a, 1e-300, 1)) - np.log(np.clip(b, 1e-300, 1))) - e @ sys.Wb["BCC"]
                grad -= grad.mean(1, keepdims=True)
                eta[p] = fix_eta_batch(y, e - kappa * dt * grad * y)
                u[:, :, j] = -_mu_batch(sys, p, y, eta[p])
            else:
                u[:, :, j] = -_mu_batch(sys, p, y, None)
        ubar = np.sum(x * u, 2, keepdims=True)
        step = np.clip(dt * (u - ubar), -2.0, 2.0)
        x_new = x * np.exp(step)
        x_new /= x_new.sum(2, keepdims=True)
        x_new = np.maximum(x_new, 1e-300)
        delta = np.max(np.abs(x_new - x))
        x = x_new
        if delta < 1e-8 and t > 200:
            break

    states = []
    n = c[None, :, None] * x
    Np = n.sum(1)
    for s in range(S):
        phases = {}
        for j, p in enumerate(P):
            if Np[s, j] > keep:
                y = n[s, :, j] / Np[s, j]
                phases[p] = dict(N=float(Np[s, j]), y=y, eta=(eta[p][s] if p in eta else None))
        states.append(dict(phases=phases, G=state_G(sys, phases)))
    return states
