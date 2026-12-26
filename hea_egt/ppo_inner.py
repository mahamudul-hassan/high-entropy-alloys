"""Replace the MINLP inner solver by independent PPO agents (architecture of the MARL-EGT paper) and
test it on the alloys where the certified MINLP prediction disagrees with experiment.

Question (from the author): are the wrong predictions caused by the MINLP failing? If so, PPO should
find states with LOWER Gibbs energy than the certified MINLP state, and/or the observed phase family.

PPO architecture, as in MARL-EGT (Other Baselines/sac_engine.py):
  * one independent agent per player (element); input = fixed context vector (outer.fixed_context);
    one hidden layer of 64 ReLU units; a policy head with one logit per pure strategy (phase) and a value
    head; Kaiming-uniform initialisation; Adam, lr 3e-4.
  * each episode: every agent samples a pure strategy from softmax(logits); its reward is the payoff of
    that strategy, -mu_ip/RT, evaluated at the population state given by all agents' current mixed
    strategies (population game: an element's mixed strategy is the share of its atoms in each phase);
    advantage = reward - value; one clipped-surrogate step (clip 0.2) + 0.5 value loss per agent.
  * BCC order parameters relax by the same gradient flow as in the replicator, one step per episode, and
    are fully relaxed for the final state.
Settings: "paper" (3,000 episodes, lr 3e-4, as in MARL-EGT validation) and "extended" (30,000 episodes,
lr 1e-3). Three seeds per alloy; the lowest-G final state is kept (generous to PPO).
Cases: every benchmark alloy whose certified prediction at 0.85 Tm differs from the reported family
(results/baseline_compare.json). Nothing here changes the model or the paper's protocol.

usage: python ppo_inner.py [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
VARIANT = "M1@0.5@-2000@7.4"
T_PRIMARY = 0.85
SETTINGS = {"paper": dict(episodes=3000, lr=3e-4), "extended": dict(episodes=30000, lr=1e-3)}
SEEDS = (0, 1, 2)


class Agent:
    """MARL-EGT PPO agent: context -> 64 ReLU -> (logits over phases, value)."""

    def __init__(self, ctx, n_act, rng, lr, hidden=64):
        k = len(ctx)
        b1, b2 = np.sqrt(6.0 / k), np.sqrt(6.0 / hidden)
        self.p = dict(w1=rng.uniform(-b1, b1, (k, hidden)), b1=np.zeros(hidden),
                      wp=rng.uniform(-b2, b2, (hidden, n_act)), bp=np.zeros(n_act),
                      wv=rng.uniform(-b2, b2, (hidden, 1)), bv=np.zeros(1))
        self.m = {n: np.zeros_like(v) for n, v in self.p.items()}
        self.v = {n: np.zeros_like(v) for n, v in self.p.items()}
        self.t, self.lr, self.ctx = 0, lr, np.asarray(ctx, float)

    def forward(self):
        pre = self.ctx @ self.p["w1"] + self.p["b1"]
        h = np.maximum(pre, 0.0)
        logits = h @ self.p["wp"] + self.p["bp"]
        value = float((h @ self.p["wv"] + self.p["bv"])[0])
        return h, pre, logits, value

    def probs(self):
        z = self.forward()[2]
        z = np.exp(z - z.max())
        return z / z.sum()

    def update(self, h, pre, logits, value, a, reward, clip=0.2):
        # first PPO step on fresh data: ratio = 1, so the clip is inactive and the gradient is the
        # policy gradient of the clipped surrogate (identical to MARL-EGT's single-step update)
        pi = np.exp(logits - logits.max()); pi /= pi.sum()
        adv = reward - value
        dlog = -adv * (np.eye(len(pi))[a] - pi)          # d(-adv * log pi_a) / d logits
        dv = 0.5 * 2.0 * (value - reward)                 # d(0.5 (V - r)^2) / dV
        g = dict(wp=np.outer(h, dlog), bp=dlog, wv=np.outer(h, [dv]), bv=np.array([dv]))
        dh = self.p["wp"] @ dlog + self.p["wv"][:, 0] * dv
        dh = dh * (pre > 0)
        g["w1"] = np.outer(self.ctx, dh); g["b1"] = dh
        self.t += 1
        for n in self.p:
            self.m[n] = 0.9 * self.m[n] + 0.1 * g[n]
            self.v[n] = 0.999 * self.v[n] + 0.001 * g[n] ** 2
            mh = self.m[n] / (1 - 0.9 ** self.t); vh = self.v[n] / (1 - 0.999 ** self.t)
            self.p[n] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def ppo_equilibrium(sys, c, episodes, lr, seed, kappa_dt=0.125):
    from outer import fixed_context
    from game import _mu_batch, state_G
    from thermo import is_bcc, fix_eta_batch
    rng = np.random.default_rng(seed)
    ctx = np.asarray(fixed_context())
    P = sys.phases
    k = sys.k
    agents = [Agent(ctx, len(P), rng, lr) for _ in range(k)]
    eta = {p: 0.3 * rng.uniform(-1, 1, (1, k)) for p in P if is_bcc(p)}
    for p in eta:
        eta[p] -= eta[p].mean(1, keepdims=True)

    def population():
        x = np.array([ag.probs() for ag in agents])                 # (k, P) shares
        n = c[:, None] * x
        Np = n.sum(0)
        Y = n / np.maximum(Np, 1e-300)                              # columns = phase compositions
        return x, Np, Y

    for ep in range(episodes):
        x, Np, Y = population()
        U = np.empty((k, len(P)))
        for j, p in enumerate(P):
            y = Y[:, j][None, :]
            if is_bcc(p):
                e = fix_eta_batch(y, eta[p])
                a_, b_ = y + e, y - e
                grad = 0.5 * (np.log(np.clip(a_, 1e-300, 1)) - np.log(np.clip(b_, 1e-300, 1))) - e @ sys.W
                grad -= grad.mean(1, keepdims=True)
                eta[p] = fix_eta_batch(y, e - kappa_dt * grad * y)
                U[:, j] = -_mu_batch(sys, p, y, eta[p])[0]
            else:
                U[:, j] = -_mu_batch(sys, p, y, None)[0]
        for i, ag in enumerate(agents):
            h, pre, logits, value = ag.forward()
            pi = np.exp(logits - logits.max()); pi /= pi.sum()
            a = int(rng.choice(len(P), p=pi))
            ag.update(h, pre, logits, value, a, float(U[i, a]))

    x, Np, Y = population()
    phases = {}
    for j, p in enumerate(P):
        if Np[j] > 1e-7:
            y = Y[:, j]
            e = None
            if is_bcc(p):
                e_rel, _ = sys.relax_order(y)
                e_cur = fix_eta_batch(y[None], eta[p])[0]
                e = e_rel if sys.g_bcc_ab(y + e_rel, y - e_rel) < sys.g_bcc_ab(y + e_cur, y - e_cur) else e_cur
            phases[p] = dict(N=float(Np[j]), y=y, eta=e)
    return phases, state_G(sys, phases), x


def run_case(case):
    from problem import HEAProblem
    from run_benchmark import _setup
    from game import classify, constitution
    from benchmark_large import pred_family
    D = _setup(VARIANT)
    P = HEAProblem(dict(name=case["name"], comp=case["comp"], target=case["target"]), D, minlp_time=1.0)
    c = P.c_known
    T = T_PRIMARY * float(np.dot(c, [D.tm[e] for e in P.el]))
    sys = P.system(T)
    out = dict(name=case["name"], observed=case["observed"], cert_G=case["cert_G"], cert_fam=case["cert_fam"],
               cert_con=case["cert_con"])
    for sname, st in SETTINGS.items():
        best = None
        t0 = time.time()
        for sd in SEEDS:
            ph, G, _ = ppo_equilibrium(sys, c, st["episodes"], st["lr"], seed=1000 + sd)
            if best is None or G < best[1]:
                best = (ph, G)
        con = constitution(classify(best[0]))
        out[sname] = dict(G=float(best[1]), con=con, fam=pred_family(con) or con, time=time.time() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from data import Data
    from benchmark_large import build_cases
    bc = {r["name"]: r for r in json.load(open(os.path.join(OUT, "baseline_compare.json")))["rows"] if "error" not in r}
    cases, _ = build_cases(Data("M1"))
    failed = [dict(c, cert_G=bc[c["name"]]["cert_G"], cert_fam=bc[c["name"]]["cert_fam"],
                   cert_con=bc[c["name"]]["cert_con"])
              for c in cases if c["name"] in bc and bc[c["name"]]["cert_fam"] != bc[c["name"]]["observed"]]
    if a.limit:
        failed = failed[:a.limit]
    print(f"failed cases: {len(failed)}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(run_case, failed, chunksize=1))
    summ = dict(n=len(rows))
    for s in SETTINGS:
        summ[s] = dict(
            lower_G_than_certified=int(sum(r[s]["G"] < r["cert_G"] - 1e-4 for r in rows)),
            equal_G=int(sum(abs(r[s]["G"] - r["cert_G"]) <= 1e-4 for r in rows)),
            higher_G=int(sum(r[s]["G"] > r["cert_G"] + 1e-4 for r in rows)),
            matches_experiment=int(sum(r[s]["fam"] == r["observed"] for r in rows)),
            same_family_as_certified=int(sum(r[s]["fam"] == r["cert_fam"] for r in rows)),
            median_G_excess=float(np.median([r[s]["G"] - r["cert_G"] for r in rows])),
            mean_time=float(np.mean([r[s]["time"] for r in rows])))
        hi = [r for r in rows if r[s]["G"] > r["cert_G"] + 1e-4 and r[s]["fam"] == r["observed"]]
        summ[s]["matches_experiment_but_higher_G"] = len(hi)
    json.dump(dict(protocol=__doc__, summary=summ, rows=rows), open(os.path.join(OUT, "ppo_inner.json"), "w"),
              indent=1, default=float)
    print(json.dumps(summ, indent=1), f"\n[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
