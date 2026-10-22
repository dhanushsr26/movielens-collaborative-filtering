"""Why memory-based CF cannot run on ML-25M: Surprise's similarity memory, computed exactly.

Surprise (similarities.pyx) allocates dense n x n arrays of 8-byte cells while computing a
similarity matrix -- 5 of them for cosine, 3 for MSD, 7 for Pearson (prods, freq, sums of
squares, ...). n = #users (user-based) or #items (item-based) in the training fold.
We count n on an actual 80% training fold, the same fold the models see.

Usage: python knn_memory.py   -> results/knn_memory.csv
"""
import os

import pandas as pd

import cf_common as C

N_ARRAYS = {"Cosine": 5, "MSD": 3, "PCC": 7}
RAM_GB = 15.7   # our laptop


def main():
    rows = []
    for data in ["100k", "1m", "25m"]:
        try:
            df = C.load_ratings(data)
        except FileNotFoundError:
            continue
        tr = df[C.fold_ids(len(df)) != 0]
        for mode, n in [("user", tr.user.nunique()), ("item", tr.item.nunique())]:
            one = n * n * 8 / 1e9
            for sim, k in N_ARRAYS.items():
                rows.append({"data": data, "knn_mode": mode, "n": n, "similarity": sim,
                             "sim_matrix_GB": one, "peak_GB": k * one,
                             "fits_in_RAM": k * one < RAM_GB * 0.8})
    out = pd.DataFrame(rows)
    os.makedirs(C.RESULTS, exist_ok=True)
    out.to_csv(os.path.join(C.RESULTS, "knn_memory.csv"), index=False, float_format="%.3f")
    print(out.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
