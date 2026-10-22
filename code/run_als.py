"""UV decomposition at scale: Spark ALS (MMDS ch. 9.4) on the same 5 folds.

Surprise keeps everything in Python dicts on one core; on 25M that does not scale. Spark's
ALS is the distributed version of the same idea (rating ~ user vector . item vector), so it
is our stand-in for the paper's SVD row on 25M. We also run it on 100K / 1M to show how
close ALS and Surprise-SVD are where both can run.

Usage: python run_als.py --data 25m [--rank 100 --reg 0.05 --iters 10 --folds 0 1 2 3 4]
"""
import argparse
import os
import time

# Spark 4 needs Java 17+; the shell default here is Java 11 (for Hadoop), so override
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"

import numpy as np
import pandas as pd

import cf_common as C


def fold_parquet(data):
    """Ratings + fold label, written once so Spark sees exactly our fold assignment."""
    path = os.path.join(C.DATA, f"folds_{data}.parquet")
    if not os.path.exists(path):
        df = C.load_ratings(data)
        df = df.assign(fold=C.fold_ids(len(df)).astype(np.int8),
                       rating=df.rating.astype(np.float32))
        df.to_parquet(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["100k", "1m", "25m"])
    ap.add_argument("--rank", type=int, default=100)   # = paper's 100 latent factors
    ap.add_argument("--reg", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
    ap.add_argument("--cores", type=int, default=10)
    ap.add_argument("--mem", default="9g")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from pyspark.ml.recommendation import ALS
    from pyspark.sql import SparkSession, functions as F

    spark = (SparkSession.builder.master(f"local[{a.cores}]").appName("mmds-als")
             .config("spark.driver.memory", a.mem)
             .config("spark.sql.shuffle.partitions", str(a.cores * 4))
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .config("spark.ui.enabled", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    spark.sparkContext.setCheckpointDir("/tmp/spark-ckpt")
    lo, hi = C.rating_scale(a.data)

    df = spark.read.parquet(fold_parquet(a.data)).cache()
    rows = []
    for f in a.folds:
        train, test = df.filter(F.col("fold") != f), df.filter(F.col("fold") == f)
        als = ALS(rank=a.rank, maxIter=a.iters, regParam=a.reg, userCol="user",
                  itemCol="item", ratingCol="rating", coldStartStrategy="nan",
                  seed=C.SEED, numUserBlocks=a.cores, numItemBlocks=a.cores,
                  checkpointInterval=5)
        t0 = time.perf_counter()
        model = als.fit(train)
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        gmean = train.agg(F.mean("rating")).first()[0]
        pred = model.transform(test).select("user", "rating", "prediction").toPandas()
        t_test = time.perf_counter() - t0

        # Like Surprise: unknown user/item -> global mean; clip to the rating scale.
        n_cold = int(pred.prediction.isna().sum())
        est = np.clip(pred.prediction.fillna(gmean).to_numpy(np.float64), lo, hi)
        r = pred.rating.to_numpy(np.float64)
        u = pred.user.to_numpy()
        row = {"data": a.data, "model": "ALS", "source": "spark-als", "knn_mode": "",
               "fold": f, "rank": a.rank, "reg": a.reg, "iters": a.iters,
               "RMSE": float(np.sqrt(np.mean((est - r) ** 2))),
               "MAE": float(np.mean(np.abs(est - r))),
               "FCP": C.fcp_np(u, r, est), "n_test": len(r), "n_cold": n_cold}
        row.update(C.topk_testset_np(u, r, est))
        row.update({"fit_s": t_fit, "test_s": t_test})
        print(f"{a.data} ALS fold{f} RMSE={row['RMSE']:.4f} MAE={row['MAE']:.4f} "
              f"FCP={row['FCP']:.4f} fit={t_fit:.0f}s cold={n_cold}", flush=True)
        rows.append(row)

    spark.stop()
    os.makedirs(C.RESULTS, exist_ok=True)
    out = a.out or os.path.join(C.RESULTS, f"als_{a.data}_folds.csv")
    new = pd.DataFrame(rows)
    if os.path.exists(out):
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    new.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
