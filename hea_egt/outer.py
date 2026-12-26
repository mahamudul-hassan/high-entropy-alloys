"""Outer optimisers: SAC (adapted from the MARL-EGT paper) and Optuna TPE.

Changes to the paper's SAC:
  * One fixed context vector, drawn once from N(0, I) with a fixed seed.
    Every run uses the same vector. The inner MINLP is exact and
    deterministic, so no context-driven exploration is needed.
  * gamma = 0. The problem is a stateless bandit (next_state == state), so
    the critic regresses the reward directly. The paper bootstrapped with
    gamma = 0.99, which only inflates Q.
  * Several gradient updates per evaluation, because the inner evaluations
    are the expensive part.
"""
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
import optuna

CONTEXT_DIM = 4
CONTEXT_SEED = 2026


def fixed_context():
    v = np.random.default_rng(CONTEXT_SEED).normal(size=CONTEXT_DIM)
    return jnp.asarray(v / np.linalg.norm(v), dtype=jnp.float32)


# ------------------------------------------------------------------ networks
def _dense(key, i, o):
    b = jnp.sqrt(6.0 / i)
    return jax.random.uniform(key, (i, o), minval=-b, maxval=b), jnp.zeros(o)


def init_actor(key, d, h=256):
    k = jax.random.split(key, 4)
    return dict(l1=_dense(k[0], CONTEXT_DIM, h), l2=_dense(k[1], h, h),
                mu=_dense(k[2], h, d), ls=_dense(k[3], h, d))


def init_critic(key, d, h=256):
    k = jax.random.split(key, 6)
    q = lambda a, b, c: dict(l1=_dense(a, CONTEXT_DIM + d, h), l2=_dense(b, h, h), out=_dense(c, h, 1))
    return dict(q1=q(*k[:3]), q2=q(*k[3:]))


def _mlp(p, x, keys):
    for kname in keys[:-1]:
        x = jax.nn.relu(x @ p[kname][0] + p[kname][1])
    return x


def actor_fwd(p, s):
    h = _mlp(p, s, ["l1", "l2", None])
    mu = h @ p["mu"][0] + p["mu"][1]
    ls = jnp.clip(h @ p["ls"][0] + p["ls"][1], -5.0, 1.0)
    return mu, ls


def actor_sample(p, s, key):
    mu, ls = actor_fwd(p, s)
    std = jnp.exp(ls)
    eps = jax.random.normal(key, mu.shape)
    pre = mu + std * eps
    a = jnp.tanh(pre)
    logp = jnp.sum(-0.5 * (eps ** 2 + jnp.log(2 * jnp.pi)) - ls, -1, keepdims=True)
    logp -= jnp.sum(jnp.log(1 - a ** 2 + 1e-6), -1, keepdims=True)
    return a, logp


def critic_fwd(p, s, a):
    x = jnp.concatenate([s, a], -1)
    outs = []
    for q in ("q1", "q2"):
        h = _mlp(p[q], x, ["l1", "l2", None])
        outs.append(h @ p[q]["out"][0] + p[q]["out"][1])
    return outs


def adam_init(p):
    z = jax.tree.map(jnp.zeros_like, p)
    return dict(m=z, v=z, t=jnp.int32(0))


def adam_step(p, g, st, lr=3e-4):
    t = st["t"] + 1
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, st["m"], g)
    v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, st["v"], g)
    p = jax.tree.map(lambda p, m, v: p - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8), p, m, v)
    return p, dict(m=m, v=v, t=t)


@jax.jit
def sac_update(actor, critic, aopt, copt, s, a, r, key, alpha):
    # gamma = 0 bandit: target is the reward itself
    def closs(cp):
        q1, q2 = critic_fwd(cp, s, a)
        return jnp.mean((q1 - r) ** 2) + jnp.mean((q2 - r) ** 2)
    critic, copt = adam_step(critic, jax.grad(closs)(critic), copt)

    def aloss(ap):
        na, lp = actor_sample(ap, s, key)
        q1, q2 = critic_fwd(critic, s, na)
        return jnp.mean(alpha * lp - jnp.minimum(q1, q2))
    actor, aopt = adam_step(actor, jax.grad(aloss)(actor), aopt)
    return actor, critic, aopt, copt


def run_sac(problem, n_evals=40, warmup=10, seed=0, alpha=0.05, updates_per_eval=20, batch=32, log=None):
    key = jax.random.PRNGKey(seed)
    ka, kc, key = jax.random.split(key, 3)
    d = problem.dim
    actor, critic = init_actor(ka, d), init_critic(kc, d)
    aopt, copt = adam_init(actor), adam_init(critic)
    ctx = fixed_context()
    S, A, Rw = [], [], []
    best = None
    history = []
    for ep in range(n_evals):
        key, k1 = jax.random.split(key)
        if ep < warmup:
            a = np.asarray(jax.random.uniform(k1, (d,), minval=-1, maxval=1))
        else:
            a = np.asarray(actor_sample(actor, ctx[None], k1)[0][0])
        res = problem(a)
        history.append(res)
        if best is None or res["reward"] > best["reward"]:
            best = dict(res, u=a)
        S.append(np.asarray(ctx)); A.append(a); Rw.append([res["reward"]])
        if log:
            log(f"SAC ep{ep:3d} r={res['reward']:+.3f} {res['constitution']:<10} best={best['reward']:+.3f}")
        if ep + 1 >= warmup:
            Sa, Aa, Ra = (jnp.asarray(np.array(x), jnp.float32) for x in (S, A, Rw))
            for _ in range(updates_per_eval):
                key, kb, ku = jax.random.split(key, 3)
                idx = jax.random.randint(kb, (min(batch, len(S)),), 0, len(S))
                actor, critic, aopt, copt = sac_update(actor, critic, aopt, copt, Sa[idx], Aa[idx], Ra[idx],
                                                       ku, jnp.float32(alpha))
    return best, history


def run_tpe(problem, n_evals=40, warmup=10, seed=0, log=None):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=warmup, multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    best = None
    history = []

    def obj(trial):
        nonlocal best
        u = np.array([trial.suggest_float(f"u{i}", -1, 1) for i in range(problem.dim)])
        res = problem(u)
        history.append(res)
        if best is None or res["reward"] > best["reward"]:
            best = dict(res, u=u)
        if log:
            log(f"TPE ep{len(history)-1:3d} r={res['reward']:+.3f} {res['constitution']:<10} best={best['reward']:+.3f}")
        return res["reward"]

    study.optimize(obj, n_trials=n_evals)
    return best, history
