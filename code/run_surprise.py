"""Run the 9 classical models of Rajesh et al. (2025) with scikit-surprise, 5-fold CV.

Usage:
  python run_surprise.py --data 100k                      # all 9 models, user-based KNN
  python run_surprise.py --data 100k --item-based         # KNN item-based instead
  python run_surprise.py --data 100k --full-catalog       # also full-catalog top-k
  python run_surprise.py --data 1m --models SVD SVD++ --jobs 5

One row per (model, fold) is appended to results/surprise_<data>_folds.csv.
"""
import argparse
import os
import resource
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from surprise import (SVD, CoClustering, Dataset, KNNBaseline, KNNBasic, Reader,
                      SVDpp, accuracy)
from surprise.prediction_algorithms.predictions import PredictionImpossible

import cf_common as C

SIMS = {"Cosine": "cosine", "PCC": "pearson", "MSD": "msd"}


def make_model(name, user_based, k=40):
    """Hyper-parameters: Surprise defaults unless the paper's Table 3 says otherwise."""
    if name.startswith("KNN"):
        family, sim = name.split("-")
        cls = KNNBasic if family == "KNNBasic" else KNNBaseline
        # k=40 is the Surprise default; the paper swept k=10..300 but never says which k
        # it reported, so the sweep is done separately (sweep_k.py).
        return cls(k=k, sim_options={"name": SIMS[sim], "user_based": user_based},
                   verbose=False)
    if name == "SVD":
        return SVD(n_factors=100, lr_all=0.005, random_state=C.SEED)
    if name == "SVD++":
        # paper Table 3: 100 factors, lr 0.005, SGD
        return SVDpp(n_factors=100, lr_all=0.005, random_state=C.SEED, cache_ratings=True)
    if name == "Co-Clustering":
        return CoClustering(random_state=C.SEED)
    raise ValueError(name)


ALL_MODELS = [f"{f}-{s}" for f in ("KNNBasic", "KNNBaseline") for s in SIMS] + \
             ["SVD", "SVD++", "Co-Clustering"]


def full_catalog_topk(algo, trainset, test_df, k=C.K, thr=C.REL_THRESHOLD):
    """Protocol B: rank *every* item the user has not rated in training.

    Recommended items that are not in the user's test fold count as not relevant.
    Uses the unclipped estimate so 5.0-clipping does not create huge ties.
    """
    n_items = trainset.n_items
    raw_items = np.array([trainset.to_raw_iid(i) for i in range(n_items)])
    P, R, N = [], [], []
    for uid, g in test_df.groupby("user"):
        trues = g.rating.to_numpy()
        n_rel = int(np.sum(trues >= thr))
        if n_rel == 0:
            continue
        test_r = dict(zip(g.item.to_numpy(), trues))
        if not trainset.knows_user(uid):
            continue
        u = trainset.to_inner_uid(uid)
        seen = {j for j, _ in trainset.ur[u]}
        cand = np.array([i for i in range(n_items) if i not in seen])
        scores = np.empty(len(cand))
        for n, i in enumerate(cand):
            try:
                est = algo.estimate(u, int(i))
                scores[n] = est[0] if isinstance(est, tuple) else est
            except PredictionImpossible:
                scores[n] = trainset.global_mean
        top = cand[np.argsort(-scores, kind="stable")[:k]]
        ranked_true = [test_r.get(raw_items[i], 0.0) for i in top]
        p, r, nd = C.topk_from_ranked(ranked_true, n_rel, trues, k, thr)
        P.append(p); R.append(r); N.append(nd)
    out = C.aggregate(P, R, N)
    return {f"full_{key}": v for key, v in out.items()}


def run_one(data, model, fold, user_based, full_catalog, k):
    df = C.load_ratings(data)
    folds = C.fold_ids(len(df))
    train_df, test_df = df[folds != fold], df[folds == fold]
    reader = Reader(rating_scale=C.rating_scale(data))
    trainset = Dataset.load_from_df(train_df, reader).build_full_trainset()
    testset = list(test_df.itertuples(index=False, name=None))

    algo = make_model(model, user_based, k)
    t0 = time.perf_counter()
    algo.fit(trainset)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    preds = algo.test(testset)
    t_test = time.perf_counter() - t0

    row = {"data": data, "model": model,
           "knn_mode": ("user" if user_based else "item") if model.startswith("KNN") else "",
           "k": k if model.startswith("KNN") else "", "fold": fold,
           "RMSE": accuracy.rmse(preds, verbose=False),
           "MAE": accuracy.mae(preds, verbose=False),
           "FCP": accuracy.fcp(preds, verbose=False)}
    row.update(C.topk_metrics_testset(preds))
    if full_catalog:
        t0 = time.perf_counter()
        row.update(full_catalog_topk(algo, trainset, test_df))
        row["full_time_s"] = time.perf_counter() - t0
    row.update({"fit_s": t_fit, "test_s": t_test,
                "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    print(f"{data} {model:20s} {row['knn_mode']:4s} fold{fold} RMSE={row['RMSE']:.4f} "
          f"fit={t_fit:.1f}s", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["100k", "1m", "25m"])
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
    ap.add_argument("--item-based", action="store_true")
    ap.add_argument("--full-catalog", action="store_true")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    tasks = [(m, f) for m in a.models for f in a.folds]
    # max_nbytes=None + fresh workers: each task loads its own data (cheap vs fitting)
    rows = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(run_one)(a.data, m, f, not a.item_based, a.full_catalog, a.k)
        for m, f in tasks)

    os.makedirs(C.RESULTS, exist_ok=True)
    out = a.out or os.path.join(C.RESULTS, f"surprise_{a.data}_folds.csv")
    new = pd.DataFrame(rows)
    if os.path.exists(out):
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    new.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
