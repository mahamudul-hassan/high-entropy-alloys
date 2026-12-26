"""One HEA design problem: element set + target phase -> reward(theta).

theta = (w_1..w_k, T), each scaled from [-1, 1] into its bounds, as in the
paper's tanh squashing. The composition is the projection of w onto the
capped simplex {c_lo <= c_i <= c_hi, sum c = 1}. This is a hard HEA bound.

The reward the outer optimizer sees tells it whether the alloy generated
from theta matches the desired condition:
  phase_score  fraction of the alloy in the target phase, from the MINLP
               equilibrium
  ess margin   invasion margin of the target pure profile, tanh-squashed.
               Positive means no competing phase can nucleate.
  feasibility  real-world solid-solution criteria (Omega, delta, dH_mix)
  basin        (search only) fraction of random replicator starts that reach
               the target. This is the paper's stability idea; validation
               uses different seeds.
  penalty      composition outside the HEA bounds (always 0 now that the
               projection keeps the composition inside the bounds)
"""
import time
import numpy as np

from thermo import AlloySystem, PHASES, base
from minlp import solve_game_equilibrium
from game import classify, constitution, phase_score, ess_margin, nash_check
from feasibility import descriptors, feasibility_score

W_PHASE, W_MARGIN, W_FEAS, W_PEN, W_BASIN = 1.0, 0.5, 0.3, 2.0, 0.5
MARGIN_SCALE = 0.05   # in RT units


def project_capped_simplex(w, lo, hi, iters=100):
    """Euclidean projection of w onto {lo <= c_i <= hi, sum c = 1} (bisection on the shift)."""
    w = np.asarray(w, float)
    a, b = np.min(w) - hi, np.max(w) - lo          # sum(clip(w - tau)) is decreasing in tau
    for _ in range(iters):
        tau = 0.5 * (a + b)
        s = np.clip(w - tau, lo, hi).sum()
        if s > 1:
            a = tau
        else:
            b = tau
    c = np.clip(w - 0.5 * (a + b), lo, hi)
    return c / c.sum()


class HEAProblem:
    def __init__(self, alloy, D, minlp_time=4.0, basin_starts=0, seed=0):
        self.basin_starts = basin_starts
        # search-time basin seeds live in [1e6, 2e6); validation uses seeds < 1e3, so they never overlap
        self._basin_rng = np.random.default_rng(seed)
        self.alloy = alloy
        self.D = D
        self.el = list(alloy["comp"].keys())
        self.k = len(self.el)
        self.target = alloy["target"]
        c0 = np.array([alloy["comp"][e] for e in self.el], float)
        self.c_known = c0 / c0.sum()
        self.c_lo = 0.05
        self.c_hi = 0.35 if self.k >= 5 else 0.5
        tm_eq = np.mean([D.tm[e] for e in self.el])
        self.T_lo, self.T_hi = 0.55 * tm_eq, 0.95 * tm_eq
        self.dim = self.k + 1
        self.minlp_time = minlp_time
        self.n_evals = 0
        self.eval_time = 0.0

        # a phase is in the strategy set only if SGTE has data for every element
        self.phases = [p for p in PHASES if all(D.has_phase(e, base(p)) for e in self.el)]
        self.dropped_phases = sorted({base(p) for p in PHASES} - {base(p) for p in self.phases})

    def system(self, T, phases=None):
        return AlloySystem(self.el, T, self.D, phases=phases if phases is not None else self.phases)

    def decode(self, u):
        """u in [-1,1]^(k+1) -> (c, T). The composition is the Euclidean projection of the
        scaled weights onto the capped simplex {c_lo <= c_i <= c_hi, sum c = 1}, so every
        proposal is inside the HEA composition bounds (hard bound, no penalty needed)."""
        u = np.clip(np.asarray(u, float), -1, 1)
        w = self.c_lo + (u[:self.k] + 1) / 2 * (self.c_hi - self.c_lo)
        c = project_capped_simplex(w, self.c_lo, self.c_hi)
        T = self.T_lo + (u[self.k] + 1) / 2 * (self.T_hi - self.T_lo)
        return c, T

    def encode(self, c, T):
        """Inverse of decode for a composition, choosing w = c scaled into range."""
        w = np.asarray(c) / np.max(c) * 0.35
        u = np.append(2 * (w - 0.05) / 0.30 - 1, 2 * (T - self.T_lo) / (self.T_hi - self.T_lo) - 1)
        return np.clip(u, -1, 1)

    def evaluate(self, c, T, with_nash=False, basin_starts=0):
        t0 = time.time()
        sol, sys, hist = solve_game_equilibrium(lambda ph: self.system(T, ph), c, time_limit=self.minlp_time)
        if not sol["ok"]:
            return dict(reward=-3.0, constitution="FAIL", phase_score=0.0, margin=-1.0, c=c, T=T)
        cls = classify(sol["phases"])
        ps = phase_score(cls, self.target)
        if len(self.target) == 1:
            margin = ess_margin(sys, c, self.target)
        else:
            nc = nash_check(sys, sol)
            margin = nc["min_driving_force"] if ps > 0.99 else -(1 - ps)
        desc = descriptors(self.el, c, self.D)
        feas, feas_flags = feasibility_score(desc)
        viol = float(np.sum(np.clip(self.c_lo - c, 0, None) + np.clip(c - self.c_hi, 0, None)))
        # basin term (paper's stability idea): fraction of random replicator starts that reach the
        # target. Only computed once the target is the equilibrium; search uses its own seeds,
        # validation uses different ones.
        basin = 0.0
        if basin_starts and ps > 0.99:
            from game import replicator_validate
            # fresh random starts for every evaluation: with a fixed seed the optimiser learns to
            # pass those particular starts (observed: 10/10 in search, 6/20 in validation)
            seed = int(self._basin_rng.integers(1_000_000, 2_000_000))
            # full phase set (incl. #2 copies), exactly as in validation. The `sys` returned by the
            # MINLP loop may lack the copies, and then metastable two-FCC/two-BCC states are
            # invisible (observed: basin 1.0 vs 0.1).
            basin = replicator_validate(self.system(T), c, self.target, n_starts=basin_starts, steps=4000,
                                        seed=seed)["rate"]
        reward = (W_PHASE * ps + W_MARGIN * np.tanh(margin / MARGIN_SCALE) + W_FEAS * feas - W_PEN * viol
                  + W_BASIN * basin)
        out = dict(reward=float(reward), constitution=constitution(cls), phase_score=float(ps), basin=float(basin),
                   margin=float(margin), feas=feas, **feas_flags, desc=desc, c=c, T=float(T),
                   minlp_status=sol["status"], minlp_gap=float(sol["gap"]),
                   certified_nash=bool(sol.get("certified_nash")), br_rounds=sol.get("rounds"), G=float(sol["G"]),
                   phases=[(lab, float(f)) for lab, f, _ in cls])
        if with_nash:
            out["nash"] = nash_check(sys, sol)
        self.n_evals += 1
        self.eval_time += time.time() - t0
        return out

    def __call__(self, u):
        c, T = self.decode(u)
        return self.evaluate(c, T, basin_starts=self.basin_starts)
