"""Model probabilities for clips the model did NOT train on, for the simulator.

    python search/clip_probs.py      writes search/clip_probs.joblib (needs baseline/train_baseline.py --final)

If the simulator used clips the model had learnt from, the model would look better than it is.
The 2,999 test clips are not used. Pools made here:
  A, B, C          validation clips, scored by the saved baseline (trained on the training clips)
  X                the 60 real X clips, each scored by a model that did not see that clip (5 folds)
  new:A, new:B...  validation clips of a brand the model never saw: stand-ins for a new brand
  new60:A, ...     the same, after adding 60 training clips of that brand, as we could do with X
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


def main():
    d = joblib.load(BASE / "features_cache.joblib")
    L = d["labels"]
    y, B = L.digits_correct.values, L.safe_brand.values
    split = L.recording_id.map(pd.read_csv(BASE / "split.csv").set_index("recording_id").split).values
    tr, va = np.where(split == "train")[0], np.where(split == "validation")[0]
    xi = np.where(B == "X")[0]
    X = T.inputs(d["mic"], L, brand=False)

    def fit(train_i, extra, test_i):
        i = np.r_[train_i, extra]
        w = np.r_[np.ones(len(train_i)), np.full(len(extra), T.FEW_WEIGHT)]
        return T.probs(T.train("trees", X[i], y[i], T.CHOSEN["trees"], w), X[test_i])

    none, jobs = np.array([], int), {}
    for b in "ABC":
        others, own, test = tr[B[tr] != b], tr[B[tr] == b], va[B[va] == b]
        jobs[f"new:{b}"] = (others, none, test)
        jobs[f"new60:{b}"] = (others, np.random.default_rng(0).choice(own, 60, replace=False), test)
    for k, (a, t) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(xi, y[xi])):
        jobs[f"X{k}"] = (np.r_[tr, va], xi[a], xi[t])
    with joblib.parallel_config("loky", inner_max_num_threads=2):
        out = dict(zip(jobs, joblib.Parallel(n_jobs=6)(joblib.delayed(fit)(*j) for j in jobs.values())))

    main_model = joblib.load(BASE / "model.joblib")["trees_mic"]
    p = T.probs(main_model, T.inputs(d["mic"], L)[va])
    parts = [(b, va[B[va] == b], p[B[va] == b]) for b in "ABC"]
    parts += [("X" if k[0] == "X" else k, jobs[k][2], v) for k, v in out.items()]
    table = pd.concat([pd.DataFrame(q, columns=[f"p{t}" for t in range(7)]).assign(
        pool=name, recording_id=L.recording_id.values[i], mic=L.mic.values[i], label=y[i]) for name, i, q in parts],
        ignore_index=True)
    # Share of each label in training, per brand. X has too few clips, so treat all counts alike.
    prior = {b: np.bincount(y[tr][B[tr] == b], minlength=7) / (B[tr] == b).sum() for b in "ABC"} | {"X": np.full(7, 1 / 7)}
    joblib.dump(dict(table=table, prior=prior), HERE / "clip_probs.joblib", compress=3)
    q = table[[f"p{t}" for t in range(7)]].values.argmax(1) == table.label
    print(q.groupby(table.pool).agg(["mean", "size"]).round(3))


if __name__ == "__main__":
    main()
