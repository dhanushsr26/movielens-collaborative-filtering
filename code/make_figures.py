"""Report figures (PNG, 200 dpi) from results/*.csv. Skips any figure whose data is missing.

Usage: python make_figures.py   -> figures/*.png
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cf_common as C

FIG = os.path.join(C.ROOT, "figures")
PAPER_C, OURS_C, FULL_C = "#2a78d6", "#eb6834", "#1baf7a"   # categorical slots 1-3
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
ORDER = ["KNNBasic-Cosine", "KNNBasic-PCC", "KNNBasic-MSD", "KNNBaseline-Cosine",
         "KNNBaseline-PCC", "KNNBaseline-MSD", "SVD", "SVD++", "Co-Clustering",
         "NCF", "DeepFM", "LightGCN"]


def cmp_long():
    p = os.path.join(C.RESULTS, "comparison_long.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    d["knn_mode"] = d.knn_mode.fillna("")
    return d


def fig_metric_dumbbell(cmp_, metric, fname, title):
    """Paper vs ours, one panel per dataset; KNN rows use user-based (+ ALS on 25M)."""
    d = cmp_[(cmp_.metric == metric) & (cmp_.knn_mode.isin(["", "user"]))]
    d = d[d.paper_mean.notna()]
    sets = [s for s in ["100K", "1M", "25M"] if s in set(d.dataset)]
    d = d.assign(label=np.where(d.source == "spark-als", "SVD (as Spark ALS)", d.model))
    labels = [m for m in ORDER if m in set(d.label)]
    if "SVD (as Spark ALS)" in set(d.label):
        labels.insert(labels.index("SVD") + 1 if "SVD" in labels else 0, "SVD (as Spark ALS)")
    ypos = dict(zip(labels, np.arange(len(labels))[::-1]))   # same rows in every panel
    fig, axes = plt.subplots(1, len(sets), figsize=(3.3 * len(sets), 4.4), sharey=True,
                             squeeze=False)
    for ax, ds in zip(axes[0], sets):
        for _, r in d[d.dataset == ds].iterrows():
            yi = ypos[r.label]
            ax.plot([r.paper_mean, r.ours_mean], [yi, yi], color=GRID, lw=2, zorder=1)
            ax.errorbar(r.paper_mean, yi, xerr=r.paper_sd, fmt="o", ms=5, color=PAPER_C,
                        elinewidth=1, capsize=2, zorder=2)
            ax.errorbar(r.ours_mean, yi, xerr=r.ours_sd, fmt="s", ms=5, color=OURS_C,
                        elinewidth=1, capsize=2, zorder=3)
        ax.set_yticks(list(ypos.values()), list(ypos.keys()))
        ax.set_title(f"MovieLens {ds}", color=INK, fontsize=9)
        ax.set_xlabel(f"{metric} (mean ± SD over 5 folds)")
        ax.grid(axis="y", visible=False)
    axes[0][0].plot([], [], "o", color=PAPER_C, label="Paper (Rajesh et al. 2025)")
    axes[0][0].plot([], [], "s", color=OURS_C, label="Our replication")
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(title, y=1.08, color=INK, fontsize=10)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_topk(fname="fig_topk_100k.png"):
    """Precision@10 on 100K: paper vs our two ranking protocols."""
    files = [f for f in glob.glob(os.path.join(C.RESULTS, "*100k_folds.csv"))]
    if not files:
        return
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["knn_mode"] = d.knn_mode.fillna("")
    d = d[d.knn_mode.isin(["", "user"])].groupby("model")[
        ["Precision@10", "full_Precision@10"]].mean()
    paper = pd.read_csv(os.path.join(C.ROOT, "paper", "paper_results_tables.csv"),
                        encoding="latin-1")
    paper = paper[paper.dataset == "100K"].set_index("method")["Precision@10"] \
        .str.split("±").str[0].astype(float)
    models = [m for m in ORDER if m in d.index]
    y = np.arange(len(models))[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    h = 0.26
    ax.barh(y + h, [paper[m] for m in models], h * 0.9, color=PAPER_C, label="Paper")
    ax.barh(y, [d.loc[m, "Precision@10"] for m in models], h * 0.9, color=OURS_C,
            label="Ours: rank the user's test items")
    ax.barh(y - h, [d.loc[m, "full_Precision@10"] for m in models], h * 0.9, color=FULL_C,
            label="Ours: rank the whole catalogue")
    ax.set_yticks(y, models); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Precision@10 on MovieLens 100K (relevant = rating ≥ 4)")
    ax.set_xlim(0, 0.7)
    for yi, m in zip(y, models):   # the full-catalogue bars are often ~0: label them
        v = d.loc[m, "full_Precision@10"]
        ax.annotate(f"{v:.3f}", (v, yi - h), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=6.5, color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=3, fontsize=7.5)
    ax.set_title("Neither standard protocol gives the paper's Precision@10", color=INK,
                 fontsize=10, loc="left")
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_ksweep(data="100k"):
    p = os.path.join(C.RESULTS, f"ksweep_{data}.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    paper = pd.read_csv(os.path.join(C.ROOT, "paper", "paper_results_tables.csv"),
                        encoding="latin-1")
    paper = paper[paper.dataset == data.upper()].set_index("method")["RMSE"] \
        .str.split("±").str[0].astype(float)
    models = [m for m in ORDER if m in set(d.model)]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2), sharex=True)
    for ax, m in zip(axes.flat, models):
        for mode, col in [("user", OURS_C), ("item", FULL_C)]:
            g = d[(d.model == m) & (d.knn_mode == mode)].groupby("k").RMSE.mean()
            ax.plot(g.index, g.values, color=col, lw=2, label=f"Ours, {mode}-based")
        ax.axhline(paper[m], color=PAPER_C, lw=1.5, ls="--", label="Paper")
        ax.set_title(m, fontsize=9, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("k (number of neighbours)")
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE (5-fold mean)")
    axes[0][0].legend(fontsize=7)
    fig.suptitle(f"KNN neighbour sweep k = 10…300 on MovieLens {data.upper()}",
                 color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"fig_ksweep_{data}.png")); plt.close(fig)


def fig_memory():
    p = os.path.join(C.RESULTS, "knn_memory.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    d = d[d.similarity == "PCC"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    sets = ["100k", "1m", "25m"]
    x = np.arange(len(sets))
    for off, mode, col in [(-0.18, "user", OURS_C), (0.18, "item", FULL_C)]:
        v = [d[(d.data == s) & (d.knn_mode == mode)].peak_GB.iloc[0] for s in sets]
        ax.bar(x + off, v, 0.34, color=col, label=f"{mode}-based")
        for xi, vi in zip(x + off, v):
            ax.annotate(f"{vi:,.2f} GB" if vi < 10 else f"{vi:,.0f} GB", (xi, vi),
                        ha="center", va="bottom", fontsize=7, color=INK2,
                        xytext=(0, 2), textcoords="offset points")
    ax.axhline(15.7, color=INK, lw=1, ls="--")
    ax.annotate("our laptop: 15.7 GB RAM", (-0.45, 15.7), ha="left", va="bottom",
                fontsize=7, color=INK, xytext=(0, 2), textcoords="offset points")
    ax.set_yscale("log"); ax.set_xticks(x, ["ML-100K", "ML-1M", "ML-25M"])
    ax.set_ylabel("Peak memory for Pearson KNN (GB, log scale)")
    ax.grid(axis="x", visible=False); ax.legend(loc="upper left", bbox_to_anchor=(0, 0.92))
    ax.set_title("Surprise's KNN needs n×n dense arrays: 25M is out of reach",
                 color=INK, fontsize=10, loc="left")
    fig.savefig(os.path.join(FIG, "fig_knn_memory.png")); plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    cmp_ = cmp_long()
    if cmp_ is not None:
        fig_metric_dumbbell(cmp_, "RMSE", "fig_rmse_paper_vs_ours.png",
                            "RMSE: paper vs our replication (lower is better)")
        fig_metric_dumbbell(cmp_, "FCP", "fig_fcp_paper_vs_ours.png",
                            "FCP: paper vs our replication (higher is better)")
    fig_topk(); fig_ksweep(); fig_memory()
    print("figures in", FIG, os.listdir(FIG))


if __name__ == "__main__":
    main()
