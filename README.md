# Scaling User-Based KNN to Massive Data: a BFR + Parallel KNN Pipeline on MovieLens

Mining of Massive Datasets course project (M.Sc Applied Statistics and Data Analytics, Amrita Vishwa
Vidyapeetham, 2026). It starts from Rajesh *et al.*, "Collaborative filtering models: an experimental and
detailed comparative study", *Scientific Reports* 15, 31667 (2025), and asks what happens to user-based
KNN collaborative filtering as the data grows from 100 thousand to 25 million ratings.

Models: KNNBasic-PCC, KNNBaseline-PCC (Pearson correlation) and SVD, on **MovieLens 100K, 1M and 25M**,
with one 80/20 train/test split and four metrics: RMSE, Precision@10, Recall@10 and F1.

## The problem
KNN has to compare every user with every other user, so its time and memory grow with the square of
the number of users. From 100K to 1M its time rises from under 2 to about 50 seconds and its memory from
0.2 to 2.4 GB. On MovieLens 25M (162,541 users) the in-memory similarity matrix of scikit-surprise
would need about **1,479 GB**, so both KNN models stop with a memory error.

## The pipeline (our extension)
1. **BFR clustering** (MMDS 7.3) groups the 162,541 users by taste while holding at most 8.7% of them
   in memory (after Xue *et al.*, SIGIR 2005: search for neighbours only inside similar clusters).
2. **Parallel within-cluster KNN**: each cluster is an independent task on six worker processes
   (after Kim, Kim and Min, J. Supercomputing 2019: split the data, compute each part in parallel).
3. **Shared hubs**: clustering alone kept only 14.5% of each user's true top-40 neighbours, because
   the best neighbours are heavy raters who belong to no single taste cluster. Adding the 5,000
   heaviest raters to every cluster recovers them.
4. **Merge** the neighbour lists and predict with KNNBaseline.

## Results on MovieLens 25M
| Method | User pairs compared | Time | RMSE (M = 40) | RMSE (M = 100) |
|---|---|---|---|---|
| In-memory KNN (scikit-surprise) | 26.4 billion (100%) | memory error (~1,479 GB) | - | - |
| Exact streamed KNN | 26.4 billion (100%) | 3,720 s | 0.8334 | 0.8141 |
| **BFR + parallel KNN (ours)** | **1.61 billion (6.1%)** | **393 s** | **0.8330** | 0.8157 |

- 16 times fewer comparisons and practically the same accuracy; top-10 metrics within 0.002 of exact KNN.
- With the same code on samples of 10,000 to 162,541 users, exact KNN grows as n² (4.2x per doubling)
  while the pipeline grows 1.6-2.8x per doubling: about 6.6 minutes against a predicted 43 minutes on
  the full data.
- SVD is still the most accurate model on the larger datasets (RMSE 0.874 on 1M, 0.776 on 25M). The
  pipeline makes an interpretable neighbourhood model feasible at scale; it does not beat matrix
  factorization.

On 100K, KNNBaseline-PCC and SVD are about equally accurate (RMSE 0.933 and 0.937) and KNNBasic-PCC
is clearly worse (1.014): correcting for user and item rating habits matters most.

## Layout
```
report/    Scaling_User_KNN_BFR_Pipeline_Report.pdf  final report (21 pages)
           CF_MovieLens_Comparative_Study_Oct2026.pdf earlier version: 7-model comparison on 100K/1M
notebook/  BFR_Parallel_KNN_Pipeline.ipynb  final notebook, already run (sections 11-13: memory error,
                                            pipeline, time complexity)
           CF_MovieLens_KNN_SVD.ipynb       earlier comparative notebook
code/      bfr_knn.py  BFR clustering, parallel KNN and prediction (numpy + scipy only)
           other files: data loading, model runners, tables and figures of the earlier study
results/   per-model, per-fold results of the earlier study (CSV)
figures/   figures, including pipeline_time_complexity.png
```
Data: [MovieLens](https://grouplens.org/datasets/movielens/) 100K, 1M and 25M (not included). To rerun
the final notebook, put them in a `Dataset/` folder next to it (`ml-100k`, `ml-1m`, `ml-25m`),
`pip install scikit-surprise pandas scipy matplotlib`, then Run All (about 1.5 hours; section 12 uses
6 CPU cores and about 8 GB of free memory).

## Tools
Python, scikit-surprise, NumPy, SciPy (sparse matrices, truncated SVD), multiprocessing, pandas,
Matplotlib, Jupyter, LaTeX.

Authors: Dhanush S R and Anila M
