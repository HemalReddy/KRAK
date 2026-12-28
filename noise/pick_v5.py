"""Version 5 of the Noise list: trainee_03 only, from the improved CNN (more varied clips, firmware known).

    python noise/pick_v5.py 0        one set of CNNs; writes noise/noise_v5.csv if it beats version 4
    python noise/pick_v5.py 0 1      two sets averaged; writes noise/noise_v6.csv if it beats version 5

New here: technician labels count as clean. How sure the CNN should be is fitted on them alone, and
the slip rate on the trainee alone. Forecast as in patterns.py, on the same planted errors as version 4.
"""
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import find_noise as N
import patterns as P
from cnn_folds import folds, saved
from pick_v2 import V1_SCORE, chances, recall, unslip

LENGTHS, V4_LENGTH = np.arange(100, 501, 10), 260
TECHNICIANS_SLIP = .001  # as in pick_v4.py


def main():
    seeds = [int(s) for s in sys.argv[1:]]
    d, parts = joblib.load(N.HERE / "fold_probs.joblib"), [t for _, t in folds()[1]]
    L = pd.read_csv(N.ROOT / "krak_dataset/train/labels.csv").set_index("recording_id").loc[d["ids"]]
    y, z, some = d["labels"]["original"], d["labels"]["planted_like_real"], np.concatenate(parts[:3])
    who, group, trainee = np.unique(L.technician, return_inverse=True)[1], (L.safe_brand + " " + L.mic).values, (L.technician == "trainee_03").values

    def cnn(seeds, recipe=""):
        p = np.zeros((len(y), 7))
        for k, t in enumerate(parts):
            p[t] = np.mean([np.load(saved("original", k, s, recipe)) for s in seeds], 0)
        return unslip(p), unslip(np.concatenate([np.mean([np.load(saved("planted_like_real", k, s, recipe)) for s in seeds], 0) for k in range(3)]))

    def judge_v4(p, q):
        chance, settings = chances(p, y, who, group)
        return chance, chances(q, z[some], who[some], group[some], settings)[0]

    def judge(p, q):
        """Chance that each label is a slip, for the true labels and for the planted ones."""
        p, q, i = p.copy(), q.copy(), np.arange(len(y))
        for g in np.unique(group):
            c = np.flatnonzero((group == g) & ~trainee)
            power = minimize_scalar(lambda t: -np.log(N.power(p[c], t)[np.arange(len(c)), y[c]]).mean(), bounds=(.3, 3), method="bounded").x
            p[group == g], q[group[some] == g] = N.power(p[group == g], power), N.power(q[group[some] == g], power)
        s = p[~trainee]
        print(f"  technician clips: exact {(s.argmax(1) == y[~trainee]).mean():.4f}, log loss {-np.log(s[np.arange(len(s)), y[~trainee]]).mean():.4f}", end="")
        rate = P.rate(pd.DataFrame(dict(right=p[i, y], slip=(p @ N.SLIP)[i, y]))[trainee])
        print(f"; trainee slip rate {rate:.3f}")

        def chance(p, y):
            i = np.arange(len(y))
            right, slip = (1 - rate) * p[i, y], rate * (p @ N.SLIP)[i, y]
            return slip / (right + slip)
        return chance(p, y), chance(q, z[some])

    trees = judge_v4(d["probs"]["original"], d["probs"]["planted_like_real"][some])
    models = {"version 4": judge_v4(*cnn([0, 1])), "version 4's CNNs, new correction": judge(*cnn([0, 1]))}
    if seeds:
        models["improved"] = judge(*cnn(seeds[:1], "both"))
    if len(seeds) > 1:
        models["improved, averaged"] = judge(*cnn(seeds, "both"))
    only = {m: (np.where(trainee, c, -1), np.where(trainee[some], q, -1)) for m, (c, q) in models.items()}
    bad, best = np.flatnonzero((z != y)[some]), {}
    for slips in (0, TECHNICIANS_SLIP, .003):
        w = np.array([.05 * trainee.sum(), slips * (~trainee).sum()])
        rng, f1 = np.random.default_rng(0), {m: [] for m in only}
        for _ in range(1000):
            draw = rng.choice(bad, len(bad))
            draws = [draw[trainee[some][draw]], draw[~trainee[some][draw]]]

            def caught(model, n):
                return w / w.sum() @ [recall(model[1][i], model[0], n) for i in draws]
            errors = V1_SCORE * 598 / (2 * caught(trees, [598])[0] - V1_SCORE)
            for m, model in only.items():
                f1[m].append(2 * caught(model, LENGTHS) * errors / (LENGTHS + errors))
        f1 = {m: np.array(v) for m, v in f1.items()}
        old = f1["version 4"][:, LENGTHS == V4_LENGTH][:, 0]
        print(f"technicians slip {slips:.1%}")
        for m, v in f1.items():
            k = np.flatnonzero(LENGTHS == V4_LENGTH)[0] if m == "version 4" else v.mean(0).argmax()
            print(f"  {m}: {np.percentile(v[:, k], [2.5, 50, 97.5]).round(3)} with {LENGTHS[k]} clips, gain over version 4 {np.percentile(v[:, k] - old, [2.5, 50, 97.5]).round(3)}")
            if slips == TECHNICIANS_SLIP:
                best[m] = LENGTHS[k], np.median(v[:, k] - old)
    *_, before, new = best  # the newest list against the one before it
    if seeds and best[new][1] > (best[before][1] if len(seeds) > 1 else 0):
        flagged = L.iloc[np.argsort(-only[new][0])[:best[new][0]]]
        assert flagged.index.is_unique and (flagged.technician == "trainee_03").all()
        flagged.index.to_series().to_csv(N.HERE / f"noise_v{4 + len(seeds)}.csv", index=False, header=["recording_id"])
        print(f"Wrote {len(flagged)} IDs; {flagged.index.isin(pd.read_csv(N.HERE / 'noise_v4.csv').recording_id).sum()} were also in version 4")
        print("By brand", flagged.safe_brand.value_counts().to_dict(), "by mic", flagged.mic.value_counts().to_dict())


if __name__ == "__main__":
    main()
