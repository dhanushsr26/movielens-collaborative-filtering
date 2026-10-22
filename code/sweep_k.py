"""KNN neighbour-count sweep, as the paper describes: k = 10, 20, ..., 300.

The paper swept k but never says which k its tables report. Sweeping on our folds shows
(a) how much k matters and (b) whether any k reproduces the paper's KNN numbers.

Usage: python sweep_k.py --data 100k [--jobs 10]   -> results/ksweep_<data>.csv
"""
import argparse
import os

import pandas as pd
from joblib import Parallel, delayed

import cf_common as C
from run_surprise import ALL_MODELS, run_one

KNN = [m for m in ALL_MODELS if m.startswith("KNN")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="100k")
    ap.add_argument("--ks", nargs="+", type=int, default=list(range(10, 301, 10)))
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    tasks = [(m, f, ub, k) for m in KNN for ub in (True, False) for k in a.ks
             for f in range(C.N_FOLDS)]
    rows = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(run_one)(a.data, m, f, ub, False, k) for m, f, ub, k in tasks)
    out = os.path.join(C.RESULTS, f"ksweep_{a.data}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
