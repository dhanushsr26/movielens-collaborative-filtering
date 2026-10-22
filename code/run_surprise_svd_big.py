"""The paper's exact SVD (scikit-surprise) on ML-25M, made to fit in 15.7 GB of RAM.

Surprise's normal path (Dataset.load_from_df -> build_full_trainset) keeps the 25M ratings
twice as Python tuples (raw_ratings + ur + ir), which does not fit. SVD.fit only reads
trainset.ur, so we build a Trainset with ur only (ir left empty) straight from numpy.
Prediction is done with the same formula as SVD.estimate + clipping, vectorized:
    est = mu + bu[u] (if known) + bi[i] (if known) + qi[i].pu[u] (if both known)

Usage: python run_surprise_svd_big.py --data 25m --folds 0
"""
import argparse
import os
import resource
import time

import numpy as np
import pandas as pd
from surprise import SVD, Trainset

import cf_common as C


def lean_trainset(u_raw, i_raw, r, scale):
    u_codes, u_uni = pd.factorize(u_raw, sort=False)
    i_codes, i_uni = pd.factorize(i_raw, sort=False)
    order = np.argsort(u_codes, kind="stable")
    uc, ic, rr = u_codes[order], i_codes[order].tolist(), r[order].tolist()
    bounds = np.r_[0, np.flatnonzero(np.diff(uc)) + 1, len(uc)]
    ur = {int(uc[s]): list(zip(ic[s:e], rr[s:e])) for s, e in zip(bounds[:-1], bounds[1:])}
    del ic, rr
    ts = Trainset(ur, {}, len(u_uni), len(i_uni), len(r), scale,
                  {int(x): n for n, x in enumerate(u_uni)},
                  {int(x): n for n, x in enumerate(i_uni)})
    ts._global_mean = float(np.mean(r))
    return ts, u_uni, i_uni


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="25m", choices=["100k", "1m", "25m"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    df = C.load_ratings(a.data)
    folds = C.fold_ids(len(df))
    lo, hi = C.rating_scale(a.data)
    out = a.out or os.path.join(C.RESULTS, f"surprise_{a.data}_folds.csv")
    for f in a.folds:
        tr, te = df[folds != f], df[folds == f]
        t0 = time.perf_counter()
        ts, u_uni, i_uni = lean_trainset(tr.user.to_numpy(), tr.item.to_numpy(),
                                         tr.rating.to_numpy(np.float64), (lo, hi))
        t_build = time.perf_counter() - t0
        algo = SVD(n_factors=100, lr_all=0.005, random_state=C.SEED)
        t0 = time.perf_counter()
        algo.fit(ts)
        t_fit = time.perf_counter() - t0

        t0 = time.perf_counter()
        ui = pd.Index(u_uni).get_indexer(te.user.to_numpy())
        ii = pd.Index(i_uni).get_indexer(te.item.to_numpy())
        ku, ki = ui >= 0, ii >= 0
        est = np.full(len(te), ts.global_mean)
        est[ku] += algo.bu[ui[ku]]
        est[ki] += algo.bi[ii[ki]]
        both = ku & ki
        est[both] += np.einsum("ij,ij->i", algo.qi[ii[both]], algo.pu[ui[both]])
        est = np.clip(est, lo, hi)
        t_test = time.perf_counter() - t0

        r, u = te.rating.to_numpy(np.float64), te.user.to_numpy()
        row = {"data": a.data, "model": "SVD", "source": "surprise", "knn_mode": "",
               "fold": f, "RMSE": float(np.sqrt(np.mean((est - r) ** 2))),
               "MAE": float(np.mean(np.abs(est - r))), "FCP": C.fcp_np(u, r, est),
               "n_cold": int((~both).sum())}
        row.update(C.topk_testset_np(u, r, est))
        row.update({"build_s": t_build, "fit_s": t_fit, "test_s": t_test,
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
        print(row, flush=True)
        new = pd.DataFrame([row])
        if os.path.exists(out):
            new = pd.concat([pd.read_csv(out), new], ignore_index=True)
        new.to_csv(out, index=False)   # save after every fold: 25M folds are slow
        del ts, algo


if __name__ == "__main__":
    main()
