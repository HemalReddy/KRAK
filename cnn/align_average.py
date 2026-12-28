"""Does averaging three aligned CNNs help with a new brand?

    python cnn/align_average.py 4 4       workers, threads each; run again to carry on after a stop

Same test as align_test.py: hide a brand, learn it from 60 clips (five picks), score its validation
clips. Then X, five-fold. Writes align_average.csv: each seed alone, and the average of all.
"""
import sys

import joblib
import numpy as np
import pandas as pd

import align_test as A
import train as T

SEEDS = range(3)  # seed 0 is the model from align_test.py


def main():
    workers, threads = int(sys.argv[1]), int(sys.argv[2])
    pool = joblib.Parallel(workers)
    pool(joblib.delayed(A.base)("aligned", b, threads, s) for s in SEEDS for b in "ABCX")
    clips, _, _, y = T.load()
    B = clips.safe_brand.values
    jobs = A.tests(B, y, *(np.flatnonzero(clips.split == s) for s in ("train", "validation", "X")))
    got = iter(pool(joblib.delayed(A.tune)("aligned", *j, threads, s) for j in jobs for s in SEEDS))
    parts = {}  # (brand, pick or shuffle) -> answers of every seed, and labels
    for b, _, test, name in jobs:
        parts.setdefault((b, name.split("_")[0]), []).append((np.stack([next(got) for _ in SEEDS]), y[test]))
    rows = []
    for (b, name), group in parts.items():
        p, label = np.concatenate([q for q, _ in group], 1), np.concatenate([t for _, t in group])
        for v, q in [*((f"seed {s}", p[s]) for s in SEEDS), ("average", p.mean(0))]:
            rows.append(dict(version=v, brand=b, pick=name, **T.score(q, label)))
    res = pd.DataFrame(rows).round(4)
    res.to_csv(T.HERE / "align_average.csv", index=False)
    print(res.groupby(["brand", "version"])[["exact", "within_one", "log_loss", "confidence_gap"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
