"""Write every number the report shows as LaTeX fragments in report/tables/.

No number in the PDF is typed by hand: edit this script (or rerun the experiments), then
rerun it. Missing results print as "--".

Usage: python make_tables.py
"""
import glob
import os

import numpy as np
import pandas as pd

import cf_common as C
from compare import load_paper

OUT = os.path.join(C.ROOT, "report", "tables")
ORDER = ["KNNBasic-Cosine", "KNNBasic-PCC", "KNNBasic-MSD", "KNNBaseline-Cosine",
         "KNNBaseline-PCC", "KNNBaseline-MSD", "SVD", "SVD++", "Co-Clustering",
         "NCF", "DeepFM", "LightGCN"]
DS = {"100k": "100K", "1m": "1M", "25m": "25M"}
PAPER = load_paper()


def esc(s):
    return s.replace("++", "{+}{+}").replace("_", r"\_")


def f4(x, nd=4):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write(name, text):
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(text)


def all_folds():
    fr = []
    for f in glob.glob(os.path.join(C.RESULTS, "*_folds.csv")):
        d = pd.read_csv(f)
        if "source" not in d:
            d["source"] = "surprise"
        fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    d["knn_mode"] = d.knn_mode.fillna("")
    d["source"] = d.source.fillna("surprise")
    return d.drop_duplicates(["data", "model", "knn_mode", "source", "fold"], keep="last")


def cmp_long():
    d = pd.read_csv(os.path.join(C.RESULTS, "comparison_long.csv"))
    d["knn_mode"] = d.knn_mode.fillna("")
    return d


def results_table(cmp_, ds, metrics=("RMSE", "MAE", "FCP")):
    """Rows = 12 paper models (+ ALS on 25M); per metric: paper, ours; dagger if p<0.05."""
    d = cmp_[(cmp_.dataset == DS[ds]) & cmp_.knn_mode.isin(["", "user"])]
    rows = []
    labels = [(m, "surprise" if i < 9 else "pytorch") for i, m in enumerate(ORDER)]
    if ds == "25m":
        labels.insert(7, ("ALS", "spark-als"))
    for m, src in labels:
        cells = [esc(m) if m != "ALS" else r"SVD as Spark ALS$^{\ast}$"]
        for met in metrics:
            r = d[(d.model == m) & (d.metric == met)]
            pr = PAPER[(PAPER.dataset == DS[ds]) & (PAPER.metric == met) &
                       (PAPER.model == ("SVD" if m == "ALS" else m))]
            pm = pr.paper_mean.iloc[0] if len(pr) else np.nan
            if len(r):
                om, osd, pv = r.ours_mean.iloc[0], r.ours_sd.iloc[0], r.welch_p.iloc[0]
                mark = r"$^{\dagger}$" if pv < 0.05 else ""
                cells += [f4(pm), f"{f4(om)}{mark}"]
            else:
                cells += [f4(pm), "--"]
        rows.append(" & ".join(cells) + r" \\")
        if m in ("KNNBaseline-MSD", "Co-Clustering"):
            rows.append(r"\addlinespace")
    head = " & ".join([r"\textbf{Model}"] + [rf"\multicolumn{{2}}{{c}}{{\textbf{{{m}}}}}"
                                              for m in metrics]) + r" \\"
    sub = " & " + " & ".join(["Paper & Ours"] * len(metrics)) + r" \\"
    cmid = " ".join(rf"\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(metrics)))
    body = "\n".join(rows)
    write(f"tab_results_{ds}.tex",
          rf"""\begin{{tabular}}{{@{{}}l{'cc' * len(metrics)}@{{}}}}
\toprule
{head}
{cmid}
{sub}
\midrule
{body}
\bottomrule
\end{{tabular}}
""")


def data_table():
    rows = []
    for ds in ["100k", "1m", "25m"]:
        s = C.summary_stats(C.load_ratings(ds))
        rows.append((DS[ds], s))
    paper = {"100K": (100000, 943, 1682, 93.695), "1M": (1000209, 6040, 3706, 95.531),
             "25M": (25000095, 162541, 62423, 99.753)}
    lines = []
    for name, s in rows:
        p = paper[name]
        lines.append(rf"{name} & {s['ratings']:,} & {s['users']:,} & {s['items']:,} & "
                     rf"{p[2]:,} & {s['sparsity_%']:.3f}\% & {p[3]:.3f}\% & "
                     rf"{s['min_rating']:g}--{s['max_rating']:g} \\")
    write("tab_data.tex", r"""\begin{tabular}{@{}lrrrrrrc@{}}
\toprule
& & & \multicolumn{2}{c}{\textbf{Items}} & \multicolumn{2}{c}{\textbf{Sparsity}} & \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
\textbf{Dataset} & \textbf{Ratings} & \textbf{Users} & Rated (ours) & Paper & Ours & Paper &
\textbf{Scale} \\
\midrule
""" + "\n".join(lines).replace(",", "{,}") + r"""
\bottomrule
\end{tabular}
""")


def topk_table(folds):
    d = folds[(folds.data == "100k") & folds.knn_mode.isin(["", "user"])]
    g = d.groupby("model")[["NDCG@10", "Precision@10", "Recall@10", "full_NDCG@10",
                            "full_Precision@10", "full_Recall@10"]].mean()
    paper = pd.read_csv(os.path.join(C.ROOT, "paper", "paper_results_tables.csv"),
                        encoding="latin-1")
    paper = paper[paper.dataset == "100K"].set_index("method")
    num = lambda s: float(s.split("±")[0])
    lines = []
    for m in ORDER:
        if m not in g.index:
            continue
        r = g.loc[m]
        lines.append(" & ".join([esc(m),
                                 f4(num(paper.loc[m, 'Precision@10']), 3),
                                 f4(num(paper.loc[m, 'Recall@10']), 3),
                                 f4(num(paper.loc[m, 'NDCG@10']), 3),
                                 f4(r['Precision@10'], 3), f4(r['Recall@10'], 3),
                                 f4(r['NDCG@10'], 3),
                                 f4(r['full_Precision@10'], 3), f4(r['full_Recall@10'], 3),
                                 f4(r['full_NDCG@10'], 3)]) + r" \\")
        if m in ("KNNBaseline-MSD", "Co-Clustering"):
            lines.append(r"\addlinespace")
    write("tab_topk_100k.tex", r"""\begin{tabular}{@{}lccccccccc@{}}
\toprule
& \multicolumn{3}{c}{\textbf{Paper}} & \multicolumn{3}{c}{\textbf{Ours A: test items}} &
\multicolumn{3}{c}{\textbf{Ours B: whole catalogue}} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
\textbf{Model} & P@10 & R@10 & N@10 & P@10 & R@10 & N@10 & P@10 & R@10 & N@10 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
""")


def paper_offsets_table():
    p = pd.read_csv(os.path.join(C.ROOT, "paper", "paper_results_tables.csv"),
                    encoding="latin-1")
    for c in ["NDCG@10", "Precision@10", "Recall@10"]:
        p[c] = p[c].str.split("±").str[0].astype(float)
    p["PR"] = (p["Precision@10"] - p["Recall@10"]).round(3)
    p["NP"] = (p["NDCG@10"] - p["Precision@10"]).round(3)
    lines = []
    for ds in ["100K", "1M", "25M"]:
        x = p[p.dataset == ds]
        mode = x.PR.mode().iloc[0]
        lines.append(rf"{ds} & {len(x)} & {x.PR.min():.3f}--{x.PR.max():.3f} & "
                     rf"{int((x.PR == mode).sum())}/{len(x)} & "
                     rf"{x.NP.min():.3f}--{x.NP.max():.3f} & "
                     rf"{x['Precision@10'].min():.3f}--{x['Precision@10'].max():.3f} \\")
    write("tab_paper_offsets.tex", r"""\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Dataset} & \textbf{Rows} & \textbf{P@10 $-$ R@10} & \textbf{Rows at mode} &
\textbf{N@10 $-$ P@10} & \textbf{P@10 range} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
""")


def user_item_table(cmp_):
    lines = []
    for m in ORDER[:6]:
        cells = [esc(m)]
        for ds in ["100K", "1M"]:
            r = cmp_[(cmp_.dataset == ds) & (cmp_.model == m) & (cmp_.metric == "RMSE")]
            pm = r.paper_mean.iloc[0] if len(r) else np.nan
            u = r[r.knn_mode == "user"].ours_mean
            i = r[r.knn_mode == "item"].ours_mean
            cells += [f4(pm), f4(u.iloc[0]) if len(u) else "--",
                      f4(i.iloc[0]) if len(i) else "--"]
        lines.append(" & ".join(cells) + r" \\")
    write("tab_user_item.tex", r"""\begin{tabular}{@{}lcccccc@{}}
\toprule
& \multicolumn{3}{c}{\textbf{100K RMSE}} & \multicolumn{3}{c}{\textbf{1M RMSE}} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
\textbf{Model} & Paper & User-based & Item-based & Paper & User-based & Item-based \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
""")


def ksweep_table():
    p = os.path.join(C.RESULTS, "ksweep_100k.csv")
    if not os.path.exists(p):
        write("tab_ksweep.tex", "% k-sweep not run yet\n")
        return
    d = pd.read_csv(p)
    paper = pd.read_csv(os.path.join(C.ROOT, "paper", "paper_results_tables.csv"),
                        encoding="latin-1")
    paper = paper[paper.dataset == "100K"].set_index("method")["RMSE"] \
        .str.split("±").str[0].astype(float)
    lines = []
    for m in ORDER[:6]:
        g = d[(d.model == m) & (d.knn_mode == "user")].groupby("k").RMSE.mean()
        gi = d[(d.model == m) & (d.knn_mode == "item")].groupby("k").RMSE.mean()
        if g.empty:
            continue
        lines.append(rf"{esc(m)} & {paper[m]:.4f} & {g.get(40, np.nan):.4f} & "
                     rf"{int(g.idxmin())} & {g.min():.4f} & {int(gi.idxmin())} & "
                     rf"{gi.min():.4f} & {g.max() - g.min():.4f} \\")
    write("tab_ksweep.tex", r"""\begin{tabular}{@{}lccccccc@{}}
\toprule
& & \multicolumn{3}{c}{\textbf{User-based}} & \multicolumn{2}{c}{\textbf{Item-based}} & \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}
\textbf{Model} & \textbf{Paper} & $k{=}40$ & best $k$ & RMSE & best $k$ & RMSE &
\textbf{Range (user)} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
""")


def memory_table():
    p = os.path.join(C.RESULTS, "knn_memory.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    lines = []
    for ds in ["100k", "1m", "25m"]:
        for mode in ["user", "item"]:
            x = d[(d.data == ds) & (d.knn_mode == mode)].set_index("similarity")
            fmt = lambda v: f"{v:,.2f}" if v < 100 else f"{v:,.0f}"
            lines.append(rf"{DS[ds]} & {mode} & {int(x.n.iloc[0]):,} & "
                         rf"{fmt(x.sim_matrix_GB.iloc[0])} & {fmt(x.loc['MSD', 'peak_GB'])} & "
                         rf"{fmt(x.loc['Cosine', 'peak_GB'])} & {fmt(x.loc['PCC', 'peak_GB'])} \\")
    write("tab_memory.tex", r"""\begin{tabular}{@{}llrrrrr@{}}
\toprule
& & & \textbf{One $n{\times}n$} & \multicolumn{3}{c}{\textbf{Peak while computing (GB)}} \\
\cmidrule(lr){5-7}
\textbf{Data} & \textbf{KNN} & $n$ & \textbf{matrix (GB)} & MSD (3$\times$) &
Cosine (5$\times$) & Pearson (7$\times$) \\
\midrule
""" + "\n".join(lines).replace(",", "{,}") + r"""
\bottomrule
\end{tabular}
""")


def runtime_table(folds):
    lines = []
    for m in ORDER + ["ALS"]:
        cells = [esc(m) if m != "ALS" else "SVD as Spark ALS"]
        for ds in ["100k", "1m", "25m"]:
            x = folds[(folds.data == ds) & (folds.model == m) &
                      folds.knn_mode.isin(["", "user"])]
            cells.append(f"{x.fit_s.mean():,.1f}" if len(x) else "--")
        if any(c != "--" for c in cells[1:]):
            lines.append(" & ".join(cells) + r" \\")
    write("tab_runtime.tex", r"""\begin{tabular}{@{}lrrr@{}}
\toprule
\textbf{Model} & \textbf{100K} & \textbf{1M} & \textbf{25M} \\
\midrule
""" + "\n".join(lines).replace(",", "{,}") + r"""
\bottomrule
\end{tabular}
""")


def macros(cmp_, folds):
    """Numbers quoted in the prose, as \newcommand macros."""
    m = []
    r = cmp_[(cmp_.metric == "RMSE")]

    def val(ds, model, col, mode=""):
        x = r[(r.dataset == ds) & (r.model == model) & (r.knn_mode == mode)]
        return x[col].iloc[0] if len(x) else np.nan
    # how many of the 100K user/model rows reproduce (Welch p >= 0.05)
    x = r[(r.dataset == "100K") & r.knn_mode.isin(["", "user"]) & r.paper_mean.notna()]
    m.append(("NReproHundredK", f"{int((x.welch_p >= 0.05).sum())}"))
    m.append(("NRowsHundredK", f"{len(x)}"))
    m.append(("NWorseHundredK", f"{int((x['diff'] > 0).sum())}"))
    x1 = r[(r.dataset == "1M") & r.knn_mode.isin(["", "user"]) & r.paper_mean.notna()]
    m.append(("NReproOneM", f"{int((x1.welch_p >= 0.05).sum())}"))
    m.append(("NRowsOneM", f"{len(x1)}"))
    m.append(("MaxAbsPctHundredK", f"{x.pct_diff.abs().max():.1f}"))
    m.append(("OursSdOneMSVD", f4(val("1M", "SVD", "ours_sd"))))
    m.append(("OursSVDOneM", f4(val("1M", "SVD", "ours_mean"))))
    m.append(("OursMSDOneM", f4(val("1M", "KNNBasic-MSD", "ours_mean", "user"))))
    m.append(("OursSVDTwentyFiveM", f4(val("25M", "SVD", "ours_mean"))))
    m.append(("OursALSTwentyFiveM", f4(val("25M", "ALS", "ours_mean"))))
    write("macros.tex", "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in m) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    cmp_, folds = cmp_long(), all_folds()
    for ds in ["100k", "1m", "25m"]:
        results_table(cmp_, ds)
    data_table(); topk_table(folds); paper_offsets_table(); user_item_table(cmp_)
    ksweep_table(); memory_table(); runtime_table(folds); macros(cmp_, folds)
    print("tables in", OUT, sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
