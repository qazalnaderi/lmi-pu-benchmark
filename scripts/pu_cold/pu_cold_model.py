"""One shared architecture + identical training harness for nnPU and weighted BCE (NumPy)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from pu_cold_features import (Standardizer, PairStore, build_oof_features, build_pool,
                              build_cold_features)


class PairMLP:
    """d_in -> H -> H -> 1, ReLU, no dropout / no batch-norm (so P and U can be forwarded
    separately without changing the function)."""

    def __init__(self, d_in, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        dims = [d_in, hidden, hidden, 1]
        self.W = [rng.normal(0, np.sqrt(2.0 / dims[i]), (dims[i], dims[i + 1])) for i in range(3)]
        self.b = [np.zeros(dims[i + 1]) for i in range(3)]

    def params(self):
        return self.W + self.b

    def clone(self):
        m = PairMLP.__new__(PairMLP)
        m.W = [w.copy() for w in self.W]
        m.b = [b.copy() for b in self.b]
        return m

    def forward(self, x, cache=False):
        h1 = np.maximum(x @ self.W[0] + self.b[0], 0)
        h2 = np.maximum(h1 @ self.W[1] + self.b[1], 0)
        z = (h2 @ self.W[2] + self.b[2])[:, 0]
        return (z, (x, h1, h2)) if cache else z

    def backward(self, cache, dz):
        x, h1, h2 = cache
        dz = dz[:, None]
        gW2 = h2.T @ dz
        gb2 = dz.sum(0)
        d2 = (dz @ self.W[2].T) * (h2 > 0)
        gW1 = h1.T @ d2
        gb1 = d2.sum(0)
        d1 = (d2 @ self.W[1].T) * (h1 > 0)
        gW0 = x.T @ d1
        gb0 = d1.sum(0)
        return [gW0, gW1, gW2, gb0, gb1, gb2]

    def fingerprint(self):
        h = hashlib.sha256()
        for p in self.params():
            h.update(np.ascontiguousarray(p).tobytes())
        return h.hexdigest()[:16]


class Adam:
    def __init__(self, params, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.wd, self.b1, self.b2, self.eps, self.t = params, lr, wd, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.p, grads)):
            g = g + self.wd * p
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)   # in-place on model arrays


@dataclass(frozen=True)
class TrainBudget:
    steps: int = 300
    n_pos_batch: int = 32
    rho_batch: int = 4          # unlabeled per positive in a minibatch (variance only)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 64
    seed: int = 0


@dataclass
class Schedule:
    p: np.ndarray               # (steps, n_pos_batch) indices into pool.pos
    u: np.ndarray               # (steps, n_pos_batch*rho_batch) indices into pool.unl

    def sha(self):
        return hashlib.sha256(self.p.tobytes() + self.u.tobytes()).hexdigest()[:16]


def make_schedule(pool, budget):
    rng = np.random.default_rng(budget.seed + 12345)
    p = rng.integers(0, pool.n_pos, (budget.steps, budget.n_pos_batch))
    u = rng.integers(0, pool.n_unl, (budget.steps, budget.n_pos_batch * budget.rho_batch))
    return Schedule(p, u)


def train(model, loss_fn, store, pool, sched, budget):
    opt = Adam(model.params(), budget.lr, budget.weight_decay)
    clipped = 0
    for s in range(budget.steps):
        ip, iu = pool.pos[sched.p[s]], pool.unl[sched.u[s]]
        xp, xu = store.gather(pool.q[ip], pool.t[ip]), store.gather(pool.q[iu], pool.t[iu])
        zp, cp = model.forward(xp, cache=True)
        zu, cu = model.forward(xu, cache=True)
        _, gzp, gzu, info = loss_fn(zp, zu)
        clipped += int(info["clipped"])
        gp, gu = model.backward(cp, gzp), model.backward(cu, gzu)
        opt.step([a + b for a, b in zip(gp, gu)])
    return {"opt_steps": opt.t, "clipped_steps": clipped}


def fit_matched(store, pool, budget, loss_a, loss_b):
    """Train two models from IDENTICAL init on IDENTICAL minibatches/optimizer/budget.
    Only the loss differs. Returns models + a comparability fingerprint."""
    base = PairMLP(store.dim, budget.hidden, budget.seed)
    ma, mb = base.clone(), base.clone()
    sched = make_schedule(pool, budget)
    init_a, init_b = ma.fingerprint(), mb.fingerprint()
    la = train(ma, loss_a, store, pool, sched, budget)
    lb = train(mb, loss_b, store, pool, sched, budget)
    fp = {"init_equal": init_a == init_b, "init_sha": init_a, "schedule_sha": sched.sha(),
          "input_dim": store.dim, "n_params": int(sum(p.size for p in base.params())),
          "opt_steps_a": la["opt_steps"], "opt_steps_b": lb["opt_steps"],
          "clipped_a": la["clipped_steps"], "clipped_b": lb["clipped_steps"]}
    return ma, mb, fp


def prepare_training(A, Xq, Xt, qvalid, tvalid, train_idx, allowed_pair_mask,
                     n_folds=5, k=10, seed=0):
    """Synthetic-only harness until identifier alignment is independently verified.

    A is a training-positive-only view; allowed_pair_mask must explicitly mark
    training candidate pairs. Held-out positive labels must never be present in A.
    """
    allowed_pair_mask = np.asarray(allowed_pair_mask, bool)
    if allowed_pair_mask.shape != A.shape or np.any((A == 1) & ~allowed_pair_mask):
        raise ValueError("A must contain only positives from allowed training pairs")
    train_idx = np.asarray(train_idx, int)
    tr_valid = train_idx[qvalid[train_idx]]
    sq = Standardizer.fit(Xq[tr_valid])
    st_ = Standardizer.fit(Xt[tvalid])
    Zq, Zt = sq.transform(Xq), st_.transform(Xt)
    POP, ST, fold_of, folds = build_oof_features(A, Zq, qvalid, train_idx, n_folds, k, seed)
    pool = build_pool(A, train_idx, qvalid, tvalid, allowed_pair_mask)
    sp = Standardizer.fit(POP[pool.q, pool.t][:, None])
    ss = Standardizer.fit(ST[pool.q, pool.t][:, None])
    store = PairStore(Zq, Zt, POP, ST, sp, ss)
    return {"store": store, "pool": pool, "scalers": (sq, st_, sp, ss), "Zq": Zq, "Zt": Zt,
            "folds": folds, "k": k}


def cold_store(prep, A, qvalid, train_idx, cold_idx):
    """Store for genuinely cold queries (refs = all training rows only)."""
    st = prep["store"]
    POPc, STc = build_cold_features(A, prep["Zq"], qvalid, np.asarray(train_idx), np.asarray(cold_idx), prep["k"])
    n_q, n_t = A.shape
    POP = np.full((n_q, n_t), np.nan)
    ST = np.full((n_q, n_t), np.nan)
    POP[cold_idx], ST[cold_idx] = POPc, STc
    return PairStore(prep["Zq"], prep["Zt"], POP, ST, st.sp, st.ss)


def score_cold(model, store, cold_idx, tvalid):
    ts = np.where(tvalid)[0]
    out = {}
    for q in cold_idx:
        out[int(q)] = (ts, model.forward(store.gather(np.full(len(ts), q), ts)))
    return out
