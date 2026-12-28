"""Choose the second Noise list, using the CNN's out-of-fold probabilities.

    python noise/pick_v2.py       writes noise/noise_v2.csv (needs cnn_folds.py and fit_folds.py)

Version 1 trusted the method's own guess of its F1 (0.40), but it really scored 0.291. So here
the errors we planted tell us which share of wrong labels a cutoff catches (its recall), and the
length of the list on the true labels is simply counted. With R real errors in the data:
    F1 = 2 x recall x R / (list length + R)
Real errors are inside the counted list, so they are not mistaken for false alarms. R itself is
unknown; the value that explains version 1's real score is used.
"""
import joblib
import numpy as np
import pandas as pd

import find_noise as N
from cnn_folds import CACHE, SLIP, T, folds, torch

V1_SCORE = .291
LENGTHS = np.arange(50, 1001, 10)


def unslip(p):
    """The CNN was trained to expect slips in the labels, so its answers already include some.
    Undo that, or tech_01 and tech_02 seem to make no mistakes at all."""
    mix = T.targets(torch.arange(7), SLIP).numpy()
    q = np.maximum(p @ np.linalg.inv(mix), 1e-5)
    return q / q.sum(1, keepdims=True)


def chances(p, y, who, group, settings=None):
    """How likely each label is a slip. settings: rates to reuse, so that cutoffs stay comparable."""
    p = N.calibrate(p, y, group)
    rates, sharpen = settings or N.fit_rates(p, y, who)
    right, slip = N.label_odds(p, y, who, rates, sharpen)
    return slip / (right + slip), (rates, sharpen)


def recall(planted, chance, lengths):
    """Share of planted errors above the cutoff that gives a list of each length on the true labels."""
    return 1 - np.searchsorted(np.sort(planted), np.sort(chance)[::-1][np.subtract(lengths, 1)]) / len(planted)


def main():
    d = joblib.load(N.HERE / "fold_probs.joblib")
    info = pd.read_csv(N.ROOT / "krak_dataset/train/labels.csv").set_index("recording_id").loc[d["ids"]]
    group = (info.safe_brand + " " + info.mic).values
    names, who = np.unique(info.technician, return_inverse=True)
    y, z = d["labels"]["original"], d["labels"]["planted_like_real"]
    parts = [t for _, t in folds()[1]]
    some = np.concatenate(parts[:3])  # clips judged by the three planted folds
    bad = (z != y)[some]
    cnn = np.zeros((len(y), 7))
    for k, t in enumerate(parts):
        cnn[t] = unslip(np.load(CACHE / f"fold_original_{k}.npy"))
    cnn_planted = np.concatenate([unslip(np.load(CACHE / f"fold_planted_like_real_{k}.npy")) for k in range(3)])
    trees, trees_planted = d["probs"]["original"], d["probs"]["planted_like_real"][some]

    v1 = pd.read_csv(N.HERE / "noise_v1.csv").recording_id
    result = {}
    for share in (0, .5, 1):  # of the CNN, the rest being trees
        chance, settings = chances(share * cnn + (1 - share) * trees, y, who, group)
        planted = chances(share * cnn_planted + (1 - share) * trees_planted, z[some], who[some], group[some], settings)[0][bad]
        result[share] = chance, planted
        print(f"CNN share {share}: slip rates {dict(zip(names, settings[0].round(3).tolist()))}, about {chance.sum():.0f} wrong")

    # Repeat with the planted errors redrawn, to see how far luck could move the answer.
    rng, runs = np.random.default_rng(0), {s: [] for s in result}
    for _ in range(1000):
        i = rng.integers(0, bad.sum(), bad.sum())
        real_errors = V1_SCORE * len(v1) / (2 * recall(result[0][1][i], result[0][0], [len(v1)])[0] - V1_SCORE)
        for s, (chance, planted) in result.items():
            runs[s].append(2 * recall(planted[i], chance, LENGTHS) * real_errors / (LENGTHS + real_errors))
        runs.setdefault("errors", []).append(real_errors)
    print("Real errors implied by version 1's score:", np.percentile(runs["errors"], [2.5, 50, 97.5]).round())
    f1 = {s: np.array(runs[s]) for s in result}
    k = f1[1].mean(0).argmax()
    for s in result:
        print(f"CNN share {s}: forecast F1 at length {LENGTHS[k]}", np.percentile(f1[s][:, k], [2.5, 50, 97.5]).round(3))
    print("Forecast by length:", dict(zip(LENGTHS[::5].tolist(), f1[1].mean(0)[::5].round(3).tolist())))

    chance = result[1][0]
    flagged = info.iloc[np.argsort(-chance)[:LENGTHS[k]]]
    ids = flagged.index
    assert ids.is_unique and ids.isin(info.index).all()
    ids.to_series().to_csv(N.HERE / "noise_v2.csv", index=False, header=["recording_id"])
    print(f"Wrote {len(ids)} IDs; {ids.isin(v1).sum()} were also in version 1")
    print("By technician", flagged.technician.value_counts().to_dict(), "by brand", flagged.safe_brand.value_counts().to_dict(), "by mic", flagged.mic.value_counts().to_dict())


if __name__ == "__main__":
    main()
