"""Shared pieces for the Rajesh et al. (2025) replication: data loading, folds, metrics.

Everything that decides *how* we measure lives here, so every model is scored the same way.
"""
import os
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")

SEED = 42          # paper gives no seed; we fix one so our runs are repeatable
N_FOLDS = 5        # paper: 5-fold CV, mean +- SD
K = 10             # paper: @10 metrics
REL_THRESHOLD = 4  # paper never states it; "relevant" = true rating >= 4 (our assumption)


def load_ratings(name):
    """Return a DataFrame with columns user, item, rating for '100k', '1m' or '25m'."""
    if name == "100k":
        df = pd.read_csv(os.path.join(DATA, "ml-100k", "u.data"), sep="\t",
                         names=["user", "item", "rating", "ts"])
    elif name == "1m":
        df = pd.read_csv(os.path.join(DATA, "ml-1m", "ratings.dat"), sep="::",
                         engine="python", names=["user", "item", "rating", "ts"])
    elif name == "25m":
        df = pd.read_csv(os.path.join(DATA, "ml-25m", "ratings.csv"),
                         dtype={"userId": np.int32, "movieId": np.int32,
                                "rating": np.float32, "timestamp": np.int64})
        df.columns = ["user", "item", "rating", "ts"]
    else:
        raise ValueError(name)
    return df[["user", "item", "rating"]]


def rating_scale(name):
    # ML-25M uses half stars 0.5..5.0 (paper's Table 4 wrongly says 1-5 for all three)
    return (0.5, 5.0) if name == "25m" else (1, 5)


def fold_ids(n_rows, seed=SEED, n_folds=N_FOLDS):
    """Random, equal-size fold label per rating row. Same labels for every model."""
    rng = np.random.default_rng(seed)
    return rng.permutation(n_rows) % n_folds


def summary_stats(df):
    n_u, n_i = df.user.nunique(), df.item.nunique()
    dens = len(df) / (n_u * n_i)
    return {"ratings": len(df), "users": n_u, "items": n_i,
            "density_%": 100 * dens, "sparsity_%": 100 * (1 - dens),
            "min_rating": df.rating.min(), "max_rating": df.rating.max()}


# ---------------------------------------------------------------- ranking metrics
def _dcg(gains):
    return float(np.sum((2.0 ** gains - 1) / np.log2(np.arange(2, len(gains) + 2))))


def topk_from_ranked(ranked_true, n_relevant, all_true_for_ideal, k=K, thr=REL_THRESHOLD):
    """Metrics for one user.

    ranked_true: true ratings of the recommended items, in recommended order (0 if the
                 item is not in the user's test set, i.e. unknown -> not relevant).
    n_relevant:  number of the user's test items with rating >= thr.
    all_true_for_ideal: the user's test ratings, used to build the ideal DCG.
    """
    top = np.asarray(ranked_true[:k], dtype=float)
    hits = int(np.sum(top >= thr))
    prec = hits / k                         # eq. (35): divide by k
    rec = hits / n_relevant                 # eq. (36)
    ideal = np.sort(np.asarray(all_true_for_ideal, dtype=float))[::-1][:k]
    idcg = _dcg(ideal)
    ndcg = _dcg(top) / idcg if idcg > 0 else 0.0   # eq. (33)-(34), gain 2^rel - 1
    return prec, rec, ndcg


def topk_metrics_testset(predictions, k=K, thr=REL_THRESHOLD):
    """Protocol A: rank each user's *test* items by predicted rating.

    This is how top-k is normally computed with scikit-surprise (its FAQ recipe).
    Users with no relevant test item are skipped (recall undefined for them).
    """
    by_user = defaultdict(list)
    for p in predictions:
        by_user[p.uid].append((p.est, p.r_ui))
    P, R, N = [], [], []
    for _, lst in by_user.items():
        trues = np.array([t for _, t in lst])
        n_rel = int(np.sum(trues >= thr))
        if n_rel == 0:
            continue
        order = sorted(lst, key=lambda x: x[0], reverse=True)
        p, r, n = topk_from_ranked([t for _, t in order], n_rel, trues, k, thr)
        P.append(p); R.append(r); N.append(n)
    return aggregate(P, R, N)


def _user_groups(user):
    """Yield index arrays, one per user, for a numpy user-id vector."""
    order = np.argsort(user, kind="stable")
    bounds = np.flatnonzero(np.diff(user[order])) + 1
    return np.split(order, bounds)


def fcp_np(user, r, est):
    """Same number as surprise.accuracy.fcp, but vectorized per user (for 25M).

    Matches Surprise exactly, including its quirk that the mean concordant / discordant
    counts are taken only over users whose count is non-zero.
    """
    nc_list, nd_list = [], []
    for idx in _user_groups(np.asarray(user)):
        ri, ei = r[idx], est[idx]
        if len(idx) > 4000:   # chunk very heavy users to bound memory
            nc = nd = 0
            for s in range(0, len(idx), 2000):
                rr, ee = ri[s:s + 2000, None], ei[s:s + 2000, None]
                nc += int(np.sum((ee > ei) & (rr > ri)))
                nd += int(np.sum((ee >= ei) & (rr < ri)))
        else:
            nc = int(np.sum((ei[:, None] > ei) & (ri[:, None] > ri)))
            nd = int(np.sum((ei[:, None] >= ei) & (ri[:, None] < ri)))
        if nc:
            nc_list.append(nc)
        if nd:
            nd_list.append(nd)
    nc, nd = np.mean(nc_list), np.mean(nd_list)
    return float(nc / (nc + nd))


def topk_testset_np(user, r, est, k=K, thr=REL_THRESHOLD):
    """Vectorized-input version of topk_metrics_testset (same numbers)."""
    P, R, N = [], [], []
    for idx in _user_groups(np.asarray(user)):
        trues = r[idx]
        n_rel = int(np.sum(trues >= thr))
        if n_rel == 0:
            continue
        ranked = trues[np.argsort(-est[idx], kind="stable")]
        p, rc, n = topk_from_ranked(ranked, n_rel, trues, k, thr)
        P.append(p); R.append(rc); N.append(n)
    return aggregate(P, R, N)


def aggregate(P, R, N):
    p, r = float(np.mean(P)), float(np.mean(R))
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0   # eq. (37) on the averaged P and R
    return {"NDCG@10": float(np.mean(N)), "Precision@10": p, "Recall@10": r, "F1": f1,
            "n_users_topk": len(P)}
