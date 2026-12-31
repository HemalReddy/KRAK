"""Out-of-fold probabilities for all 20,000 A/B/C clips, with true and with corrupted labels.

    python noise/fit_folds.py        writes noise/fold_probs.joblib (needs baseline/features.py)

A model that has seen a clip's label can simply remember it, wrong or not. So each clip is
judged by a model trained on the other four fifths. To learn how well this catches errors, we
repeat it with errors we planted ourselves. They exist only in memory and in fold_probs.joblib;
labels.csv is never touched.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "baseline"
sys.path.insert(0, str(BASE))
import train_baseline as T  # noqa: E402

OUT = HERE / "fold_probs.joblib"
RATE = .05  # share of labels we corrupt on purpose


def main():
    d = joblib.load(BASE / "features_cache.joblib")
    L = d["labels"][d["labels"].safe_brand != "X"]
    X = T.inputs(d["mic"], d["labels"])[L.index]
    y, rng = L.digits_correct.values, np.random.default_rng(21)
    trainee = pd.read_csv(T.F.tf.DATA / "train/labels.csv").technician.str.startswith("trainee").values

    def slip(bad):
        """Move the chosen labels one count up or down, staying within 0 to 6."""
        z, step = y.copy(), np.where(rng.random(len(y)) < .5, -1, 1)
        step = np.where((y + step < 0) | (y + step > 6), -step, step)
        z[bad] += step[bad]
        return z

    labels = {"original": y}
    bad, z = rng.random(len(y)) < RATE, y.copy()
    z[bad] = (y[bad] + rng.integers(1, 7, bad.sum())) % 7  # any other count
    labels["planted_random"] = z
    labels["planted_off_by_one"] = slip(rng.random(len(y)) < RATE)
    # The real errors look like slips of one, mostly by the trainee, so plant some like that too.
    labels["planted_like_real"] = slip(rng.random(len(y)) < np.where(trainee, .065, .015))
    group = L.safe_brand + L.mic + L.digits_correct.astype(str)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=3).split(X, group))

    def fit(z, a, t):
        return T.probs(T.train("trees", X[a], z[a], T.CHOSEN["trees"]), X[t])

    saved = joblib.load(OUT) if OUT.exists() else dict(probs={}, labels={})
    done = {n: p for n, p in saved["probs"].items() if np.array_equal(saved["labels"][n], labels.get(n))}  # already trained
    jobs = [(n, a, t) for n in labels if n not in done for a, t in folds]
    with joblib.parallel_config("loky", inner_max_num_threads=2):
        got = joblib.Parallel(n_jobs=6)(joblib.delayed(fit)(labels[n], a, t) for n, a, t in jobs)
    probs = {n: done.get(n, np.zeros((len(y), 7))) for n in labels}
    for (n, _, t), p in zip(jobs, got):
        probs[n][t] = p
    joblib.dump(dict(ids=L.recording_id.values, labels=labels, probs=probs), OUT, compress=3)
    for n in labels:
        print(n, "changed", (labels[n] != y).sum(), "out-of-fold match", round((probs[n].argmax(1) == labels[n]).mean(), 4))


if __name__ == "__main__":
    main()
