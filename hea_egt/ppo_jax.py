"""PPO inner solver in JAX, with the structure of the author's MARL-EGT notebooks
(5 Player Game Experiments/*/B1_premium_fully_governed.ipynb, run_inner):
  * agents stacked with jax.vmap: context -> 64 tanh units -> (logits over strategies, value);
    W1 ~ N(0, 2/ctx_dim), W2 and Wv ~ 0.01 N(0,1); padded strategies masked with valid_mask;
  * one jit-compiled lax.scan over episodes; each episode every agent samples a pure strategy by Gumbel
    argmax, gets its reward, and takes one PPO clipped-surrogate step (clip 0.2, value loss 0.5) with
    Adam (lr 3e-4);
  * all alloys are padded to the same number of elements and phases and run at once with jax.vmap.
Adaptation to the alloy game (population game): player = element, strategy = phase, the agent's
softmax = share of the element's atoms in each phase; reward of the sampled phase = -mu_ip/RT at the
population state of all agents' current mixed strategies. BCC order parameters relax by gradient flow
(as in the replicator), one step per episode; the final state is relaxed fully and evaluated with the same
NumPy code as the MINLP results.
One run per alloy, 5,000 episodes (author's choice). All 344 benchmark alloys + Al0.3CoCrFeNi at 0.85 Tm.

usage: python ppo_jax.py [--episodes 5000]
"""
import argparse
import json
import os
import time
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
VARIANT = "M1@0.5@-2000@7.4"
T_PRIMARY = 0.85
PHASE_ORDER = ["LIQ", "FCC", "FCC#2", "HCP", "BCC", "BCC#2"]
CTX_DIM, WIDTH, CTX_SEED = 6, 64, 2026
NB = 20                       # padded number of breakpoints of the structural curves
YMIN = 1e-300


# ------------------------------------------------------------------ case data (padded arrays)
def case_arrays(sys, c, K):
    from thermo import base
    k = sys.k
    P = len(PHASE_ORDER)
    G0 = np.zeros((P, K)); pmask = np.zeros(P); isbcc = np.zeros(P)
    xs = np.tile(np.arange(NB, dtype=float), (P, 1)); es = np.zeros((P, NB)); ei = np.zeros((P, K))
    for j, p in enumerate(PHASE_ORDER):
        if p not in sys.phases:
            continue
        b = base(p)
        pmask[j] = 1.0
        isbcc[j] = float(b == "BCC")
        G0[j, :k] = sys.G0[b]
        if b in sys.curve:
            x_, e_, e_i = sys.curve[b]
            n = len(x_)
            assert n <= NB
            xs[j, :n] = x_; es[j, :n] = e_
            xs[j, n:] = x_[-1] + np.arange(1, NB - n + 1)        # flat extension, strictly increasing
            es[j, n:] = e_[-1]
            ei[j, :k] = e_i
        else:
            xs[j] = np.arange(NB) - 1.0                             # zero curve (liquid)
    W = np.zeros((K, K)); W[:k, :k] = sys.W
    z = np.zeros(K); z[:k] = sys.z
    cc = np.zeros(K); cc[:k] = c
    emask = np.zeros(K); emask[:k] = 1.0
    return dict(G0=G0, pmask=pmask, isbcc=isbcc, xs=xs, es=es, ei=ei, W=W, z=z, c=cc, emask=emask)


# ------------------------------------------------------------------ thermodynamics in JAX
def _struct(xs, es, ei, z, y):
    zb = y @ z
    E = jnp.interp(zb, xs, es)
    j = jnp.clip(jnp.searchsorted(xs, zb, side="right") - 1, 0, NB - 2)
    slope = (es[j + 1] - es[j]) / (xs[j + 1] - xs[j])
    return E - y @ ei, slope * z - ei


def _fix_eta(y, e, emask, ymin=2e-12):
    lim = jnp.maximum(y - ymin, 0.0) * emask
    e = jnp.clip(e, -lim, lim)
    pos = jnp.sum(jnp.where(e > 0, e, 0.0)); neg = -jnp.sum(jnp.where(e < 0, e, 0.0))
    sp = jnp.where(pos > neg, neg / jnp.maximum(pos, 1e-300), 1.0)
    sn = jnp.where(neg > pos, pos / jnp.maximum(neg, 1e-300), 1.0)
    return jnp.where(e > 0, e * sp, e * sn)


def _mu_phase(d, j, y, eta):
    """Chemical potentials (/RT) of all elements in phase j at composition y (BCC with order eta)."""
    G0, W, z = d["G0"][j], d["W"], d["z"]
    xs, es, ei = d["xs"][j], d["es"][j], d["ei"][j]
    y = jnp.clip(y, YMIN, 1.0)
    s, ds = _struct(xs, es, ei, z, y)
    # disordered
    dd = G0 + jnp.log(y) + W @ y + ds
    gd = y @ G0 + jnp.sum(y * jnp.log(y)) + 0.5 * y @ W @ y + s
    mu_d = gd + dd - y @ dd
    # BCC two-sublattice
    a = jnp.clip(y + eta, YMIN, 1.0); b = jnp.clip(y - eta, YMIN, 1.0)
    db = G0 + 0.5 * (jnp.log(a) + jnp.log(b)) + 0.5 * W @ (a + b) + ds
    gb = y @ G0 + 0.5 * jnp.sum(a * jnp.log(a) + b * jnp.log(b)) + 0.5 * a @ W @ b + s
    mu_b = gb + db - y @ db
    return jnp.where(d["isbcc"][j] > 0, mu_b, mu_d)


# ------------------------------------------------------------------ agents (as in the notebook)
def init_agents(key, n_players, n_act):
    keys = jax.random.split(key, n_players)

    def one(k):
        k1, k2, k3 = jax.random.split(k, 3)
        return dict(W1=jax.random.normal(k1, (CTX_DIM, WIDTH)) * jnp.sqrt(2 / CTX_DIM), b1=jnp.zeros(WIDTH),
                    W2=jax.random.normal(k2, (WIDTH, n_act)) * 0.01, b2=jnp.zeros(n_act),
                    Wv=jax.random.normal(k3, (WIDTH, 1)) * 0.01, bv=jnp.zeros(1))
    return jax.vmap(one)(keys)


def agents_forward(params, ctx):
    def one(p):
        h = jnp.tanh(ctx @ p["W1"] + p["b1"])
        return h @ p["W2"] + p["b2"], (h @ p["Wv"] + p["bv"])[0]
    return jax.vmap(one)(params)


def gumbel_argmax(key, logits, mask):
    g = -jnp.log(-jnp.log(jax.random.uniform(key, logits.shape) + 1e-20) + 1e-20)
    return jnp.argmax(jnp.where(mask > 0, logits + g, -1e30))


def run_inner(params, ctx, keys, d, eta0, lr=3e-4, clip=0.2, kappa_dt=0.125):
    K, P = d["G0"].shape[1], d["G0"].shape[0]
    vmask = d["emask"][:, None] * d["pmask"][None, :]                # (K, P)
    nval = jnp.sum(d["emask"])

    def population(logits):
        x = jax.nn.softmax(jnp.where(vmask > 0, logits, -1e30), axis=1) * d["emask"][:, None]
        n = d["c"][:, None] * x
        Np = n.sum(0)
        return x, n / jnp.maximum(Np, 1e-300)                          # shares, phase compositions (K,P)

    def payoffs(Y, eta):
        def one(j):
            return -_mu_phase(d, j, Y[:, j], eta[j])
        return jax.vmap(one, out_axes=1)(jnp.arange(P))                # (K, P)

    def relax_eta(Y, eta):
        def one(j):
            y = Y[:, j]
            e = _fix_eta(y, eta[j], d["emask"])
            a = jnp.clip(y + e, YMIN, 1.0); b = jnp.clip(y - e, YMIN, 1.0)
            gr = (0.5 * (jnp.log(a) - jnp.log(b)) - d["W"] @ e) * d["emask"]
            gr = gr - jnp.sum(gr) / nval * d["emask"]
            return jnp.where(d["isbcc"][j] > 0, _fix_eta(y, e - kappa_dt * gr * y, d["emask"]), eta[j])
        return jax.vmap(one)(jnp.arange(P))

    def step(carry, key):
        params, m, v, t, eta = carry
        logits, vals = agents_forward(params, ctx)
        _, Y = population(logits)
        eta = relax_eta(Y, eta)
        U = payoffs(Y, eta)
        akeys = jax.random.split(key, K)
        actions = jax.vmap(gumbel_argmax)(akeys, logits, vmask)
        rewards = U[jnp.arange(K), actions] * d["emask"]
        logp = jax.vmap(lambda l, a, mm: jax.nn.log_softmax(jnp.where(mm > 0, l, -1e30))[a])(logits, actions, vmask)
        adv = lax.stop_gradient(rewards - vals)

        def loss(params):
            lg, vl = agents_forward(params, ctx)
            lp = jax.vmap(lambda l, a, mm: jax.nn.log_softmax(jnp.where(mm > 0, l, -1e30))[a])(lg, actions, vmask)
            r = jnp.exp(lp - logp); rc = jnp.clip(r, 1 - clip, 1 + clip)
            pol = -jnp.sum(jnp.minimum(r * adv, rc * adv) * d["emask"]) / nval
            val = 0.5 * jnp.sum(((vl - rewards) ** 2) * d["emask"]) / nval
            return pol + val
        g = jax.grad(loss)(params)
        m = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        v = jax.tree_util.tree_map(lambda v, g: 0.999 * v + 0.001 * g * g, v, g)
        mh = jax.tree_util.tree_map(lambda m: m / (1 - 0.9 ** (t + 1)), m)
        vh = jax.tree_util.tree_map(lambda v: v / (1 - 0.999 ** (t + 1)), v)
        params = jax.tree_util.tree_map(lambda p, m, v: p - lr * m / (jnp.sqrt(v) + 1e-8), params, mh, vh)
        return (params, m, v, t + 1, eta), None

    m0 = jax.tree_util.tree_map(jnp.zeros_like, params)
    v0 = jax.tree_util.tree_map(jnp.zeros_like, params)
    (params, _, _, _, eta), _ = lax.scan(step, (params, m0, v0, 0, eta0), keys)
    logits, _ = agents_forward(params, ctx)
    x, Y = population(logits)
    return x, Y, eta


@partial(jax.jit, static_argnums=(4,))
def run_all(params_b, ctx, keys_b, data_b, n_episodes, eta_b, lr=3e-4):
    del n_episodes
    return jax.vmap(lambda p, k, d, e: run_inner(p, ctx, k, d, e, lr=lr))(params_b, keys_b, data_b, eta_b)


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="only compare JAX and NumPy payoffs")
    ap.add_argument("--failed-only", action="store_true", help="only alloys whose certified prediction is wrong")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    from data import Data
    from benchmark_large import build_cases, pred_family
    from problem import HEAProblem
    from run_benchmark import _setup
    from known_alloys import KNOWN_ALLOYS
    from game import _mu_batch, state_G, classify, constitution
    from thermo import is_bcc

    D = _setup(VARIANT)
    bc = {r["name"]: r for r in json.load(open(os.path.join(OUT, "baseline_compare.json")))["rows"] if "error" not in r}
    cases, _ = build_cases(Data("M1"))
    cases = [c for c in cases if c["name"] in bc]
    al03 = [x for x in KNOWN_ALLOYS if x["name"] == "Al0.3CoCrFeNi"][0]
    cases.append(dict(name="Al0.3CoCrFeNi", comp=al03["comp"], target=al03["target"], observed="FCC"))
    if a.failed_only:
        cases = [c for c in cases if c["name"] not in bc or bc[c["name"]]["cert_fam"] != bc[c["name"]]["observed"]]
    if a.limit:
        cases = cases[:a.limit]
    K = max(len(c["comp"]) for c in cases)
    systems, datas = [], []
    for cs in cases:
        Pb = HEAProblem(dict(name=cs["name"], comp=cs["comp"], target=cs["target"]), D, minlp_time=1.0)
        T = T_PRIMARY * float(np.dot(Pb.c_known, [D.tm[e] for e in Pb.el]))
        sys = Pb.system(T)
        systems.append((Pb, sys, T))
        datas.append(case_arrays(sys, Pb.c_known, K))

    # ---- correctness check: JAX payoffs == NumPy payoffs on random states
    rng = np.random.default_rng(0)
    worst = 0.0
    for (Pb, sys, T), d in list(zip(systems, datas))[:20]:
        k = sys.k
        for p in sys.phases:
            j = PHASE_ORDER.index(p)
            y = rng.dirichlet(np.ones(k))
            e = np.zeros(k)
            if is_bcc(p):
                from thermo import fix_eta_batch
                e = fix_eta_batch(y[None], 0.3 * rng.uniform(-1, 1, (1, k)) * y)[0]
            yp = np.zeros(K); yp[:k] = y; ep = np.zeros(K); ep[:k] = e
            mj = np.asarray(_mu_phase({kk: jnp.asarray(v) for kk, v in d.items()}, j, jnp.asarray(yp), jnp.asarray(ep)))[:k]
            mn = _mu_batch(sys, p, y[None], e[None] if is_bcc(p) else None)[0]
            worst = max(worst, float(np.max(np.abs(mj - mn))))
    print(f"payoff check (JAX vs NumPy), max |diff| = {worst:.2e}", flush=True)
    if a.check:
        return

    from minlp import solve_game_equilibrium
    from thermo import fix_eta_batch
    P = len(PHASE_ORDER)
    ctx = jnp.asarray(np.random.default_rng(CTX_SEED).normal(size=CTX_DIM))
    root = jax.random.PRNGKey(2026)

    def certified(cs, Pb, sys, T):
        if cs["name"] in bc:
            b = bc[cs["name"]]
            return b["cert_G"], b["cert_con"], b["cert_fam"]
        sol, _, _ = solve_game_equilibrium(lambda ph: Pb.system(T, ph), Pb.c_known, time_limit=1.0)
        con = constitution(classify(sol["phases"]))
        return float(sol["G"]), con, pred_family(con) or con

    def evaluate(i, x_b, Y_b, eta_out, cs, Pb, sys, T):
        k = sys.k
        c = Pb.c_known
        phases = {}
        for p in sys.phases:
            jj = PHASE_ORDER.index(p)
            Np = float(np.sum(c * x_b[i, :k, jj]))
            if Np > 1e-7:
                y = Y_b[i, :k, jj]; y = y / y.sum()
                e = None
                if is_bcc(p):
                    e_cur = fix_eta_batch(y[None], eta_out[i, jj, :k][None])[0]
                    e_rel, _ = sys.relax_order(y)
                    e = e_rel if sys.g_bcc_ab(y + e_rel, y - e_rel) < sys.g_bcc_ab(y + e_cur, y - e_cur) else e_cur
                phases[p] = dict(N=Np, y=y, eta=e)
        G = state_G(sys, phases)
        con = constitution(classify(phases))
        cG, ccon, cfam = certified(cs, Pb, sys, T)
        state = {p: dict(N=v["N"], y=[float(t) for t in v["y"]],
                         eta=None if v["eta"] is None else [float(t) for t in v["eta"]]) for p, v in phases.items()}
        return dict(name=cs["name"], observed=cs["observed"], ppo_G=float(G), ppo_con=con,
                    ppo_fam=pred_family(con) or con, max_share=float(np.min(np.max(x_b[i, :k, :], axis=1))),
                    cert_G=cG, cert_con=ccon, cert_fam=cfam, ppo_state=state)

    rows, t_ppo = [], 0.0
    n_all = len(cases)
    for b0 in range(0, n_all, a.batch):
        idx = list(range(b0, min(b0 + a.batch, n_all)))
        while len(idx) < a.batch:                 # pad the last batch (same shapes, no recompilation)
            idx.append(idx[-1])
        n = len(idx)
        data_b = {kk: jnp.asarray(np.stack([datas[i][kk] for i in idx])) for kk in datas[0]}
        kb = jax.random.fold_in(root, b0)
        kp, ke, kh = jax.random.split(kb, 3)
        params_b = jax.vmap(lambda k: init_agents(k, K, P))(jax.random.split(kp, n))
        keys_b = jax.vmap(lambda k: jax.random.split(k, a.episodes))(jax.random.split(ke, n))
        eta_b = 0.3 * jax.random.uniform(kh, (n, P, K), minval=-1, maxval=1) * data_b["c"][:, None, :]
        eta_b = eta_b - eta_b.sum(-1, keepdims=True) / jnp.maximum(data_b["emask"].sum(-1), 1)[:, None, None] * data_b["emask"][:, None, :]
        t0 = time.time()
        x_b, Y_b, eta_out = run_all(params_b, ctx, keys_b, data_b, a.episodes, eta_b, a.lr)
        x_b = np.asarray(x_b); Y_b = np.asarray(Y_b); eta_out = np.asarray(eta_out)
        t_ppo += time.time() - t0
        seen = set()
        for bi, i in enumerate(idx):
            if i in seen:
                continue
            seen.add(i)
            rows.append(evaluate(bi, x_b, Y_b, eta_out, cases[i], *systems[i]))
        m = len(rows)
        ok = sum(r["ppo_fam"] == r["observed"] for r in rows)
        okc = sum(r["cert_fam"] == r["observed"] for r in rows)
        low = sum(r["ppo_G"] < r["cert_G"] - 1e-4 for r in rows)
        lowok = sum(r["ppo_G"] < r["cert_G"] - 1e-4 and r["ppo_fam"] == r["observed"] for r in rows)
        conv = sum(r["max_share"] > 0.95 for r in rows)
        print(f"[{m:3d}/{n_all}] PPO correct {ok:3d}/{m} | MINLP correct {okc:3d}/{m} | "
              f"PPO lower G than MINLP {low:3d}/{m} (of which correct {lowok}) | agents converged {conv}/{m} "
              f"| PPO time {t_ppo:.1f}s", flush=True)

    def summ(rs):
        return dict(n=len(rs),
                    ppo_lower_G=int(sum(r["ppo_G"] < r["cert_G"] - 1e-4 for r in rs)),
                    ppo_equal_G=int(sum(abs(r["ppo_G"] - r["cert_G"]) <= 1e-4 for r in rs)),
                    ppo_higher_G=int(sum(r["ppo_G"] > r["cert_G"] + 1e-4 for r in rs)),
                    ppo_matches_exp=int(sum(r["ppo_fam"] == r["observed"] for r in rs)),
                    cert_matches_exp=int(sum(r["cert_fam"] == r["observed"] for r in rs)),
                    ppo_same_family_as_cert=int(sum(r["ppo_fam"] == r["cert_fam"] for r in rs)),
                    ppo_matches_exp_with_lower_G=int(sum(r["ppo_fam"] == r["observed"] and r["ppo_G"] < r["cert_G"] - 1e-4
                                                         for r in rs)),
                    median_G_excess=float(np.median([r["ppo_G"] - r["cert_G"] for r in rs])),
                    converged_agents=int(sum(r["max_share"] > 0.95 for r in rs)))
    tag = "failed" if a.failed_only else "all"
    res = dict(protocol=__doc__, episodes=a.episodes, ppo_time_s=t_ppo, summary=summ(rows), rows=rows)
    json.dump(res, open(os.path.join(OUT, f"ppo_jax_{tag}_{a.episodes}_lr{a.lr:g}.json"), "w"), indent=1, default=float)
    print(json.dumps(res["summary"], indent=1, default=float))


if __name__ == "__main__":
    main()
