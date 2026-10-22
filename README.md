# A Comparative Study of Collaborative Filtering Models on MovieLens

Mining of Massive Datasets course project (M.Sc Applied Statistics and Data Analytics, Amrita Vishwa
Vidyapeetham, 2026), based on Rajesh *et al.*, "Collaborative filtering models: an experimental and
detailed comparative study", *Scientific Reports* 15, 31667 (2025).

Seven recommender models from two families are implemented and compared on **MovieLens 100K and 1M**:

- **Neighbourhood (k-NN) models:** KNNBasic and KNNBaseline, each with cosine, Pearson and MSD similarity,
  user-based and item-based.
- **Matrix factorization:** SVD (latent factors learned by stochastic gradient descent).

Evaluation: one random 80/20 train/test split (seed 42), RMSE, Precision@10, Recall@10 and F1,
a neighbour-count (k) sweep, a paired bootstrap test and a time/memory cost comparison.

## Key findings
- On 100K, the KNNBaseline models and SVD are about equally accurate (RMSE about 0.93); correcting for
  user and item bias is the most important design choice for a neighbourhood model.
- On 1M, **SVD is best on all four metrics** (RMSE 0.874 vs 0.885 for the best k-NN model); a paired
  bootstrap puts the difference at 0.018-0.021 (95% CI).
- The k sweep shows an elbow near k = 40.
- SVD is also far cheaper: about 4 s and 0.5 GB on 1M, vs 42-53 s and up to 2.4 GB for k-NN, whose
  similarity matrix grows with the square of the number of users or items.

## Layout
```
code/      data loading, shared folds and metrics, model runners, tables and figures
notebook/  CF_MovieLens_KNN_SVD.ipynb: the whole study, one idea per cell (runs in ~8 min on 100K)
results/   per-model, per-fold results (CSV)
figures/   figures used in the report
report/    CF_MovieLens_Report.pdf
```
Data: [MovieLens](https://grouplens.org/datasets/movielens/) (downloaded by the code, not included).

## Tools
Python, scikit-surprise, pandas, NumPy, Matplotlib, Jupyter.

Authors: Dhanush S R and Anila M
