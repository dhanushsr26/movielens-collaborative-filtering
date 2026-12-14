"""BFR clustering + parallel within-cluster user-KNN for MovieLens 25M (notebook section 12).

Only numpy and scipy are needed. The similarity step runs in separate processes, so this code
lives in a .py file (Windows can only start worker processes from importable code).
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp

SHRINK = 100   # shrinkage of the pearson_baseline similarity (scikit-surprise default)
K = 40         # neighbours used per prediction (scikit-surprise default)


# ------------------------------------------------------------------ baselines and residuals
def baselines(u, i, r, n_users, n_items, reg_i=10, reg_u=15, epochs=10):
    """b_u and b_i as in scikit-surprise (ALS, 10 epochs)."""
    mu = r.mean()
    bu, bi = np.zeros(n_users), np.zeros(n_items)
    cnt_u, cnt_i = np.bincount(u, minlength=n_users), np.bincount(i, minlength=n_items)
    for _ in range(epochs):
        bi = np.bincount(i, r - mu - bu[u], n_items) / (reg_i + cnt_i)
        bu = np.bincount(u, r - mu - bi[i], n_users) / (reg_u + cnt_u)
    return mu, bu, bi


def user_vectors(Z, d=32, seed=42):
    """Each user as a point in 32 dimensions: rank-32 SVD of the residual matrix, unit length."""
    from scipy.sparse.linalg import svds
    v0 = np.random.default_rng(seed).standard_normal(min(Z.shape)).astype(np.float32)
    U, s, _ = svds(Z.astype(np.float32), k=d, v0=v0)
    X = U * s
    return (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)).astype(np.float64)


# ------------------------------------------------------------------ BFR (MMDS 7.3)
def _nearest(X, C, batch=4000):
    lab = np.empty(len(X), np.int64)
    for s in range(0, len(X), batch):
        x = X[s:s + batch]
        d2 = (x ** 2).sum(1)[:, None] - 2 * x @ C.T + (C ** 2).sum(1)[None, :]
        lab[s:s + batch] = d2.argmin(1)
    return lab


def kmeans(X, k, iters=15, seed=42):
    """k-means with k-means++ starting points."""
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    d2 = ((X - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
    C = np.array(C)
    for _ in range(iters):
        lab = _nearest(X, C)
        n = np.bincount(lab, minlength=k)
        S = np.stack([np.bincount(lab, X[:, j], k) for j in range(X.shape[1])], 1)
        C = np.where(n[:, None] > 0, S / np.maximum(n, 1)[:, None], C)
    return _nearest(X, C)


class Summary:
    """What BFR keeps about a set of clusters: N, SUM and SUMSQ only (2d + 1 numbers each)."""

    def __init__(self, X, lab, k):
        self.N = np.bincount(lab, minlength=k).astype(float)
        self.SUM = np.stack([np.bincount(lab, X[:, j], k) for j in range(X.shape[1])], 1)
        self.SUMSQ = np.stack([np.bincount(lab, X[:, j] ** 2, k) for j in range(X.shape[1])], 1)

    def add(self, X, lab):
        np.add.at(self.N, lab, 1)
        np.add.at(self.SUM, lab, X)
        np.add.at(self.SUMSQ, lab, X ** 2)

    def nearest(self, X, batch=4000):
        """Nearest cluster and its Mahalanobis distance (each dimension scaled by the cluster's std)."""
        N = np.maximum(self.N, 1)[:, None]
        c = self.SUM / N
        w = 1 / np.maximum(self.SUMSQ / N - c ** 2, 1e-12)
        idx, dist = np.empty(len(X), np.int64), np.empty(len(X))
        for s in range(0, len(X), batch):
            x = X[s:s + batch]
            d2 = (x ** 2) @ w.T - 2 * x @ (c * w).T + (c ** 2 * w).sum(1)[None, :]
            idx[s:s + batch] = d2.argmin(1)
            dist[s:s + batch] = np.sqrt(np.maximum(d2[np.arange(len(x)), idx[s:s + batch]], 0))
        return idx, dist


def bfr(X, k, n_chunks=20, alpha=1.0, seed=42):
    """BFR: the users arrive in 20 chunks. A point within Mahalanobis distance alpha*sqrt(d) of a
    Discard-Set (DS) cluster joins it and is forgotten (only N, SUM, SUMSQ change). Otherwise it is
    tested against the Compressed-Set (CS) mini-clusters, and otherwise kept in the Retained Set
    (RS). The RS is clustered into new CS mini-clusters as it grows. At the end every CS and RS
    point joins its nearest DS cluster. Returns the labels and the most points held at once."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    chunks = np.array_split(rng.permutation(n), n_chunks)
    thr = alpha * np.sqrt(d)
    labels = np.full(n, -1, np.int64)              # DS id, or -(2 + CS id) while in the CS
    first = chunks[0]
    labels[first] = kmeans(X[first], k, seed=seed)
    DS, CS, rs = Summary(X[first], labels[first], k), None, np.zeros(0, np.int64)
    held = len(first)
    for ids in chunks[1:]:
        near, dist = DS.nearest(X[ids])
        ok = dist < thr
        DS.add(X[ids[ok]], near[ok])
        labels[ids[ok]] = near[ok]
        rest = ids[~ok]
        if CS is not None and len(rest):
            nc, dc = CS.nearest(X[rest])
            okc = dc < thr
            CS.add(X[rest[okc]], nc[okc])
            labels[rest[okc]] = -(2 + nc[okc])
            rest = rest[~okc]
        rs = np.concatenate([rs, rest])
        held = max(held, len(ids) + len(rs))
        if len(rs) >= 4 * k:                       # cluster the RS into mini-clusters
            m = max(2, len(rs) // 4)
            lab = kmeans(X[rs], m, iters=5, seed=seed)
            grow = np.bincount(lab, minlength=m)[lab] >= 2
            if grow.any():
                keep = np.unique(lab[grow])
                remap = np.full(m, -1)
                remap[keep] = np.arange(len(keep))
                new = Summary(X[rs[grow]], remap[lab[grow]], len(keep))
                base = 0 if CS is None else len(CS.N)
                if CS is None:
                    CS = new
                else:
                    CS.N = np.concatenate([CS.N, new.N])
                    CS.SUM, CS.SUMSQ = np.vstack([CS.SUM, new.SUM]), np.vstack([CS.SUMSQ, new.SUMSQ])
                labels[rs[grow]] = -(2 + base + remap[lab[grow]])
                rs = rs[~grow]
    if CS is not None:                             # each CS mini-cluster joins its nearest DS cluster
        cs_to_ds = DS.nearest(CS.SUM / np.maximum(CS.N, 1)[:, None])[0]
        in_cs = labels < -1
        labels[in_cs] = cs_to_ds[-(labels[in_cs] + 2)]
    if len(rs):
        labels[rs] = DS.nearest(X[rs])[0]
    return labels, held


# ------------------------------------------------------------------ similarity (one task per block)
_M = {}


def _load(path):
    f = np.load(path)
    shape = tuple(f["shape"])
    z = f["z"]
    _M["Z"] = sp.csr_matrix((z, f["ind"], f["ptr"]), shape=shape)
    _M["B"] = sp.csr_matrix((np.ones_like(z), f["ind"], f["ptr"]), shape=shape)
    _M["Z2"] = sp.csr_matrix((z ** 2, f["ind"], f["ptr"]), shape=shape)


def similarity_block(task):
    """pearson_baseline similarity of the users in `rows` with the users in `cand`, computed only
    over the movies both rated, shrunk by (n-1)/(n-1+100). Keeps each row's top_m positive ones."""
    rows, cand, top_m = task
    Z, B, Z2 = _M["Z"], _M["B"], _M["Z2"]
    BC = B[cand].T.tocsr()
    A = (Z[rows] @ Z[cand].T.tocsr()).toarray()           # sum of z_u * z_v
    N = (B[rows] @ BC).toarray()                           # number of common movies
    den = np.sqrt((Z2[rows] @ BC).toarray() * (B[rows] @ Z2[cand].T.tocsr()).toarray())
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(den > 0, A / den * (N - 1) / (N - 1 + SHRINK), 0.0)
    S[rows[:, None] == cand[None, :]] = 0                  # a user is not their own neighbour
    m = min(top_m, S.shape[1])
    top = np.argpartition(-S, m - 1, axis=1)[:, :m]
    ts = np.take_along_axis(S, top, 1)
    o = np.argsort(-ts, axis=1, kind="stable")
    top, ts = np.take_along_axis(top, o, 1), np.take_along_axis(ts, o, 1)
    return rows, np.where(ts > 0, cand[top], -1).astype(np.int32), np.maximum(ts, 0).astype(np.float32)


def neighbours(tasks, n_users, csr_path, workers, top_m=100):
    """Run the blocks in parallel (map) and collect every user's top-M list (reduce)."""
    NB = np.full((n_users, top_m), -1, np.int32)
    SM = np.zeros((n_users, top_m), np.float32)
    with ProcessPoolExecutor(workers, initializer=_load, initargs=(csr_path,)) as ex:
        for rows, nb, sm in ex.map(similarity_block, [(r, c, top_m) for r, c in tasks]):
            NB[rows, :nb.shape[1]], SM[rows, :sm.shape[1]] = nb, sm
    return NB, SM


def _block(n_cand):
    """Rows per task, so one task's similarity matrix stays around 4 million numbers."""
    return int(np.clip(4_000_000 // n_cand, 50, 400))


def exact_tasks(users):
    """Exact KNN: every user is compared with every other user."""
    b = _block(len(users))
    return [(users[s:s + b], users) for s in range(0, len(users), b)]


def pipeline_tasks(users, labels, hubs):
    """BFR + KNN: every user is compared with its own cluster plus the shared hub users."""
    tasks = []
    for c in np.argsort(-np.bincount(labels)):             # biggest clusters first
        members = users[labels == c]
        cand = np.union1d(members, hubs)
        b = _block(len(cand))
        tasks += [(members[s:s + b], cand) for s in range(0, len(members), b)]
    return tasks


def n_pairs(tasks):
    return sum(len(r) * len(c) for r, c in tasks)


# ------------------------------------------------------------------ prediction
def predict(NB, SM, M, train_key, train_z, n_items, te_u, te_i, base, chunk=50_000):
    """User-based KNNBaseline: among the user's top-M neighbours who rated the movie, use the 40
    most similar; prediction = baseline + weighted mean of their residuals, clipped to 0.5..5."""
    est = np.clip(base, 0.5, 5.0)
    ok = np.flatnonzero((te_u >= 0) & (te_i >= 0))
    for s in range(0, len(ok), chunk):
        q = ok[s:s + chunk]
        V, S = NB[te_u[q], :M], SM[te_u[q], :M].astype(np.float64)
        key = V.astype(np.int64) * n_items + te_i[q][:, None]
        p = np.clip(np.searchsorted(train_key, key), 0, len(train_key) - 1)
        use = (V >= 0) & (S > 0) & (train_key[p] == key)
        use &= np.cumsum(use, axis=1) <= K
        num, den = (S * train_z[p] * use).sum(1), (S * use).sum(1)
        has = den > 0
        est[q[has]] = np.clip(base[q[has]] + num[has] / den[has], 0.5, 5.0)
    return est


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
