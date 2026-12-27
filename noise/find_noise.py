"""Rank clips by how likely their label is wrong, and choose a cutoff.

    python noise/find_noise.py       writes noise/noise_v1.csv (needs fold_probs.joblib)

Where the model is nearly sure, leftover misses are almost all one count off, and the trainee
has about three times as many. So the question asked of every label is: how likely is a slip
of one here, given what the model heard and who labelled it? Hard clips (brand A on the phone)
get spread-out probabilities, so they are not flagged just for being hard.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# SLIP[t, y]: if the truth is t and the technician slips by one, how likely label y is.
SLIP = np.diag(np.full(6, .5), 1) + np.diag(np.full(6, .5), -1)
SLIP /= SLIP.sum(1, keepdims=True)


def power(p, t):
    q = p ** t
    return q / q.sum(1, keepdims=True)


def calibrate(p, y, group):
    """Per brand and mic, soften or sharpen p so its confidence matches how often it is right."""
    out = p.copy()
    for g in np.unique(group):
        i = np.flatnonzero(group == g)
        loss = lambda t: -np.log(power(p[i], t)[np.arange(len(i)), y[i]]).mean()  # noqa: E731
        out[i] = power(p[i], minimize_scalar(loss, bounds=(.3, 3), method="bounded").x)
    return out


def label_odds(p, y, who, rates, sharpen):
    """Probability of the written label if it is right, and if it is a slip."""
    q, i = power(p, sharpen), np.arange(len(y))
    return (1 - rates[who]) * q[i, y], rates[who] * (q @ SLIP)[i, y]


def fit_rates(p, y, who):
    """Slip rate of each technician that best explains the labels."""
    def loss(w):
        right, slip = label_odds(p, y, who, 1 / (1 + np.exp(-w[:3])), np.exp(w[3]))
        return -np.log(right + slip).mean()
    w = minimize(loss, [-3, -3, -3, 0], method="Nelder-Mead", options=dict(fatol=1e-7, maxiter=1500)).x
    return 1 / (1 + np.exp(-w[:3])), np.exp(w[3])


def best_cutoff(chance):
    """How many to flag. Expected F1 = 2 x expected hits / (flagged + expected wrong labels)."""
    hits = np.cumsum(np.sort(chance)[::-1])
    f1 = 2 * hits / (np.arange(1, len(chance) + 1) + chance.sum())
    k = f1.argmax()
    return k + 1, hits[k] / (k + 1), hits[k] / chance.sum(), f1[k]


def check(score, bad, k):
    hit = bad[np.argsort(-score)[:k]].sum()
    return f"precision {hit / k:.2f}  recall {hit / bad.sum():.2f}  F1 {2 * hit / (k + bad.sum()):.2f}"


def main():
    d = joblib.load(HERE / "fold_probs.joblib")
    info = pd.read_csv(ROOT / "krak_dataset/train/labels.csv").set_index("recording_id").loc[d["ids"]]
    group = (info.safe_brand + " " + info.mic).values
    names, who = np.unique(info.technician, return_inverse=True)
    real = d["labels"]["original"]
    for name, y in d["labels"].items():
        p = calibrate(d["probs"][name], y, group)
        rates, sharpen = fit_rates(p, y, who)
        right, slip = label_odds(p, y, who, rates, sharpen)
        chance = slip / (right + slip)
        k, precision, recall, f1 = best_cutoff(chance)
        print(f"== {name}: slip rates {dict(zip(names, rates.round(3).tolist()))}, about {chance.sum():.0f} wrong; flag {k}, "
              f"expected precision {precision:.2f} recall {recall:.2f} F1 {f1:.2f}")
        if name == "original":
            keep = dict(p=p, rates=rates, sharpen=sharpen, chance=chance, k=k)
            continue
        # Real errors count as false alarms here, because we only know the ones we planted.
        bad, low = y != real, -p[np.arange(len(y)), y]
        print(f"   {bad.sum()} planted. Slip score: {check(chance, bad, k)}")
        print(f"   {'':9s}low own probability: {check(low, bad, k)}")

    p, chance, k = keep["p"], keep["chance"], keep["k"]
    miss = p.argmax(1) != real
    for level in (.9, .95, .97):
        sure = p.max(1) >= level
        print(f"== Model at least {level:.0%} sure: misses", {n: f"{miss[sure & (who == i)].mean():.1%} of {(sure & (who == i)).sum()}" for i, n in enumerate(names)})
    rng, boot = np.random.default_rng(0), []
    for _ in range(30):
        i = rng.integers(0, len(real), len(real))
        boot.append((fit_rates(p[i], real[i], who[i])[0] * np.bincount(who)).sum())
    print("== Wrong labels, 95% bootstrap range (sampling error only)", np.percentile(boot, [2.5, 97.5]).round())

    flagged = info.iloc[np.argsort(-chance)[:k]]
    flagged.index.to_series().to_csv(HERE / "noise_v1.csv", index=False, header=["recording_id"])
    print("== Flagged by technician", flagged.technician.value_counts().to_dict())
    print(pd.crosstab(flagged.safe_brand, flagged.mic).to_string())

    # X: probabilities from models that did not see that clip. Too few clips to calibrate or test.
    x = joblib.load(ROOT / "search/clip_probs.joblib")["table"].query("pool == 'X'")
    tech = pd.read_csv(ROOT / "krak_dataset/brand_x_examples/labels.csv").set_index("recording_id").technician[x.recording_id]
    right, slip = label_odds(x[[f"p{t}" for t in range(7)]].values, x.label.values, np.searchsorted(names, tech), keep["rates"], keep["sharpen"])
    cx = slip / (right + slip)
    print("== X clips above the cutoff:", x.recording_id[cx >= np.sort(chance)[-k]].tolist(), "highest chance", cx.max().round(2))


if __name__ == "__main__":
    main()
