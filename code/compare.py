"""Paper vs ours: one row per (dataset, model, knn_mode, metric).

For each cell we report
  ours mean+-SD (5 folds), paper mean+-SD, difference, % difference,
  z = (ours - paper) / paper_SD          (how many of the paper's SDs we are away)
  Welch t-test from the two mean+-SD summaries with n=5 each (scipy ttest_ind_from_stats).

Usage: python compare.py            -> results/comparison_long.csv + comparison_<metric>.csv
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

import cf_common as C

METRICS = ["RMSE", "MAE", "FCP", "NDCG@10", "Precision@10", "Recall@10", "F1"]
DS_NAME = {"100k": "100K", "1m": "1M", "25m": "25M"}


def load_paper():
    raw = pd.read_csv(os.path.join(C.ROOT, "paper", "paper_results_tables.csv"),
                      encoding="latin-1")
    rows = []
    for _, r in raw.iterrows():
        for m in METRICS:
            mean, sd = r[m].split("±")
            rows.append({"dataset": r.dataset, "model": r.method, "metric": m,
                         "paper_mean": float(mean), "paper_sd": float(sd)})
    return pd.DataFrame(rows)


def load_ours():
    frames = [pd.read_csv(f) for f in glob.glob(os.path.join(C.RESULTS, "*_folds.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df["dataset"] = df["data"].map(DS_NAME)
    df["knn_mode"] = df["knn_mode"].fillna("")
    if "source" not in df:
        df["source"] = "surprise"
    df["source"] = df["source"].fillna("surprise")
    keys = ["dataset", "model", "knn_mode", "source"]
    # keep the latest run if a (model, fold) was repeated
    df = df.drop_duplicates(keys + ["fold"], keep="last")
    long = df.melt(id_vars=keys + ["fold"], value_vars=[m for m in METRICS if m in df],
                   var_name="metric").dropna(subset=["value"])
    g = long.groupby(keys + ["metric"])["value"]
    return g.agg(ours_mean="mean", ours_sd="std", n_folds="count").reset_index()


def main():
    paper, ours = load_paper(), load_ours()
    # Spark ALS is our stand-in for the paper's SVD row (same UV-decomposition model)
    ours["paper_model"] = ours.model.replace({"ALS": "SVD"})
    cmp_ = ours.merge(paper.rename(columns={"model": "paper_model"}),
                      on=["dataset", "paper_model", "metric"], how="left")
    cmp_["diff"] = cmp_.ours_mean - cmp_.paper_mean
    cmp_["pct_diff"] = 100 * cmp_["diff"] / cmp_.paper_mean
    cmp_["z_vs_paper_sd"] = cmp_["diff"] / cmp_.paper_sd
    a = lambda c: cmp_[c].to_numpy(float)
    t, p = stats.ttest_ind_from_stats(a("ours_mean"), a("ours_sd"), a("n_folds"),
                                      a("paper_mean"), a("paper_sd"), 5, equal_var=False)
    cmp_["welch_t"], cmp_["welch_p"] = t, p
    order = {"100K": 0, "1M": 1, "25M": 2}
    cmp_ = cmp_.sort_values(["dataset", "knn_mode", "model", "metric"],
                            key=lambda s: s.map(order) if s.name == "dataset" else s)
    out = os.path.join(C.RESULTS, "comparison_long.csv")
    cmp_.to_csv(out, index=False, float_format="%.4f")
    print("wrote", out)

    # readable wide table per metric: paper | ours | diff
    for m in ["RMSE", "MAE", "FCP", "Precision@10"]:
        w = cmp_[cmp_.metric == m].copy()
        w["ours"] = w.apply(lambda r: f"{r.ours_mean:.4f}±{r.ours_sd:.4f}", axis=1)
        w["paper"] = w.apply(lambda r: "" if np.isnan(r.paper_mean)
                             else f"{r.paper_mean:.4f}±{r.paper_sd:.3f}", axis=1)
        cols = ["dataset", "source", "knn_mode", "model", "paper", "ours", "diff",
                "pct_diff", "welch_p"]
        w[cols].to_csv(os.path.join(C.RESULTS, f"comparison_{m.replace('@', '_at_')}.csv"),
                       index=False, float_format="%.4f")
        print(f"\n== {m}")
        print(w[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
