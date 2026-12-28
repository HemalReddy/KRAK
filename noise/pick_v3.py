"""Version 3 of the Noise list: average CNNs trained from several seeds.

    python noise/pick_v3.py 0 1       seeds to average; writes noise/noise_v3.csv

Forecast exactly as in pick_v2.py, on the same planted errors, so the two can be compared.
"""
import sys

import joblib
import numpy as np
import pandas as pd

import find_noise as N
from cnn_folds import folds, saved
from pick_v2 import LENGTHS, V1_SCORE, chances, recall, unslip


def main():
    seeds = [int(s) for s in sys.argv[1:]]
    d = joblib.load(N.HERE / "fold_probs.joblib")
    info = pd.read_csv(N.ROOT / "krak_dataset/train/labels.csv").set_index("recording_id").loc[d["ids"]]
    group = (info.safe_brand + " " + info.mic).values
    names, who = np.unique(info.technician, return_inverse=True)
    y, z = d["labels"]["original"], d["labels"]["planted_like_real"]
    parts = [t for _, t in folds()[1]]
    some = np.concatenate(parts[:3])
    bad = (z != y)[some]

    def judge(p, q):
        """Slip chances for the true labels, and for the planted errors."""
        chance, settings = chances(p, y, who, group)
        return chance, chances(q, z[some], who[some], group[some], settings)[0][bad], settings[0]

    def cnn(seeds):
        p = np.zeros((len(y), 7))
        for k, t in enumerate(parts):
            p[t] = np.mean([np.load(saved("original", k, s)) for s in seeds], 0)
        q = np.concatenate([np.mean([np.load(saved("planted_like_real", k, s)) for s in seeds], 0) for k in range(3)])
        print(f"seeds {seeds}: out-of-fold match with labels {(p.argmax(1) == y).mean():.4f}")
        return judge(unslip(p), unslip(q))

    trees = judge(d["probs"]["original"], d["probs"]["planted_like_real"][some])
    models = {**{f"seed {s}": cnn([s]) for s in seeds}, "average": cnn(seeds)}
    v1, v2 = (pd.read_csv(N.HERE / f"noise_v{n}.csv").recording_id for n in (1, 2))
    rng, f1 = np.random.default_rng(0), {m: [] for m in models}
    for _ in range(1000):  # redraw the planted errors, the same draw for every model
        i = rng.integers(0, bad.sum(), bad.sum())
        errors = V1_SCORE * len(v1) / (2 * recall(trees[1][i], trees[0], [len(v1)])[0] - V1_SCORE)
        for m, (chance, planted, _) in models.items():
            f1[m].append(2 * recall(planted[i], chance, LENGTHS) * errors / (LENGTHS + errors))
    f1 = {m: np.array(v) for m, v in f1.items()}
    best = {m: v.mean(0).argmax() for m, v in f1.items()}
    for m, k in best.items():
        print(f"{m}: slip rates {dict(zip(names, models[m][2].round(3).tolist()))}, best length {LENGTHS[k]}, "
              f"forecast F1 {np.percentile(f1[m][:, k], [2.5, 50, 97.5]).round(3)}, at 440 {f1[m][:, 39].mean():.3f}")
    gain = f1["average"][:, best["average"]] - f1["seed 0"][:, best["seed 0"]]
    print("average minus version 2:", np.percentile(gain, [2.5, 50, 97.5]).round(3))

    flagged = info.iloc[np.argsort(-models["average"][0])[:LENGTHS[best["average"]]]]
    assert flagged.index.is_unique
    flagged.index.to_series().to_csv(N.HERE / "noise_v3.csv", index=False, header=["recording_id"])
    print(f"Wrote {len(flagged)} IDs; {flagged.index.isin(v2).sum()} were also in version 2")
    print("By technician", flagged.technician.value_counts().to_dict(), "by brand", flagged.safe_brand.value_counts().to_dict())


if __name__ == "__main__":
    main()
