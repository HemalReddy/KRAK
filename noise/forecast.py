"""What the Noise lists share: how likely each label is a slip, and what F1 a list would score.

A slip means the label is one count off. The forecast uses errors we planted ourselves: they tell us which
share of wrong labels a list catches (its recall), and the length of the list on the true labels is simply
counted. With R real errors in the data:
    F1 = 2 x recall x R / (list length + R)
Real errors are inside the counted list, so they are not mistaken for false alarms. R itself is unknown;
the value that explains version 1's real score is used.
"""
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V1_SCORE, V1_LENGTH = .291, 598  # what version 1 really scored on the site
# SLIP[t, y]: if the truth is t and the technician slips by one, how likely label y is.
SLIP = np.diag(np.full(6, .5), 1) + np.diag(np.full(6, .5), -1)
SLIP /= SLIP.sum(1, keepdims=True)


def load():
    """The 20,000 A, B and C clips, their labels, and the same labels with planted errors."""
    from cnn_folds import folds  # here, so that version 1 can run without the CNN's files
    d = joblib.load(HERE / "fold_probs.joblib")
    L = pd.read_csv(ROOT / "krak_dataset/train/labels.csv").set_index("recording_id").loc[d["ids"]]
    names, who = np.unique(L.technician, return_inverse=True)
    y, z, parts = d["labels"]["original"], d["labels"]["planted_like_real"], [t for _, t in folds()[1]]
    some = np.concatenate(parts[:3])  # the CNN heard planted errors in three folds only
    return SimpleNamespace(L=L, names=names, who=who, group=(L.safe_brand + " " + L.mic).values,
                           trainee=(L.technician == "trainee_03").values,
                           y=y, planted=z[some], some=some, bad=np.flatnonzero((z != y)[some]), parts=parts,
                           trees=(d["probs"]["original"], d["probs"]["planted_like_real"][some]))


def cnn(d, seeds, recipe=""):
    """The CNN's answers, averaged over seeds: trained on the true labels, and on the planted ones."""
    from cnn_folds import saved

    def mean(name, k):
        return np.mean([np.load(saved(name, k, s, recipe)) for s in seeds], 0)
    p = np.zeros((len(d.y), 7))
    for k, t in enumerate(d.parts):
        p[t] = mean("original", k)
    return unslip(p), unslip(np.concatenate([mean("planted_like_real", k) for k in range(3)]))


def unslip(p):
    """The CNN was trained to expect slips in the labels, so its answers already include some.
    Undo that, or tech_01 and tech_02 seem to make no mistakes at all."""
    from cnn_folds import SLIP as EXPECTED, T, torch
    q = np.maximum(p @ np.linalg.inv(T.targets(torch.arange(7), EXPECTED).numpy()), 1e-5)
    return q / q.sum(1, keepdims=True)


def power(p, t):
    q = p ** t
    return q / q.sum(1, keepdims=True)


def sharpness(p, y):
    """The power that makes p's confidence match how often it is right."""
    i = np.arange(len(y))
    return minimize_scalar(lambda t: -np.log(power(p, t)[i, y]).mean(), bounds=(.3, 3), method="bounded").x


def calibrate(p, y, group):
    """Soften or sharpen p for each group (brand and mic) on its own."""
    out = p.copy()
    for g in np.unique(group):
        i = group == g
        out[i] = power(p[i], sharpness(p[i], y[i]))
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


def rate(g):
    """Slip rate that best explains a group's labels: where the slope of the likelihood is 0."""
    right, slip = g.right.values, g.slip.values
    low, high = 1e-5, .5
    for _ in range(16):
        r = (low + high) / 2
        if ((slip - right) / (right + r * (slip - right))).sum() > 0:
            low = r
        else:
            high = r
    return r


def judge(d, p, q):
    """How likely each true label is a slip, the same for the planted labels, and each technician's slip rate."""
    settings = fit_rates(calibrate(p, d.y, d.group), d.y, d.who)

    def chance(p, y, who, group):
        right, slip = label_odds(calibrate(p, y, group), y, who, *settings)
        return slip / (right + slip)
    return chance(p, d.y, d.who, d.group), chance(q, d.planted, d.who[d.some], d.group[d.some]), settings[0]


def trainee_only(d, model):
    """Never flag a technician's clip."""
    return np.where(d.trainee, model[0], -1), np.where(d.trainee[d.some], model[1], -1)


def recall(planted, chance, lengths):
    """Share of planted errors above the cutoff that gives a list of each length on the true labels."""
    return 1 - np.searchsorted(np.sort(planted), np.sort(chance)[::-1][np.subtract(lengths, 1)]) / len(planted)


def forecast(d, trees, models, lengths, technicians_slip=None, tries=1000):
    """F1 of every model at every list length, one row per redraw of the planted errors, and R for each redraw.

    technicians_slip: weigh the planted errors as if the technicians slipped this often and the trainee 5%.
    """
    rng, f1, real = np.random.default_rng(0), {m: [] for m in models}, []
    for _ in range(tries):  # every model gets the same redraw
        draws, w = [rng.choice(d.bad, len(d.bad))], np.ones(1)
        if technicians_slip is not None:
            own = d.trainee[d.some][draws[0]]
            draws = [draws[0][own], draws[0][~own]]
            w = np.array([.05 * d.trainee.sum(), technicians_slip * (~d.trainee).sum()])

        def caught(model, n):
            return w / w.sum() @ [recall(model[1][i], model[0], n) for i in draws]
        real.append(V1_SCORE * V1_LENGTH / (2 * caught(trees, [V1_LENGTH])[0] - V1_SCORE))
        for m, model in models.items():
            f1[m].append(2 * caught(model, lengths) * real[-1] / (lengths + real[-1]))
    return {m: np.array(v) for m, v in f1.items()}, np.array(real)


def middle(x):
    """Lower end, middle and upper end of the 95% range."""
    return np.percentile(x, [2.5, 50, 97.5]).round(3)


def write(d, version, chance, length):
    """Save the most suspicious clips as the list, and describe it."""
    flagged = d.L.iloc[np.argsort(-chance)[:length]]
    assert flagged.index.is_unique
    flagged.index.to_series().to_csv(HERE / f"noise_v{version}.csv", index=False, header=["recording_id"])
    before = {v: flagged.index.isin(pd.read_csv(HERE / f"noise_v{v}.csv").recording_id).sum() for v in range(1, version)}
    print(f"Wrote {length} IDs;", ", ".join(f"{n} also in version {v}" for v, n in before.items()))
    for fact in ("technician", "safe_brand", "mic"):
        print(" ", flagged[fact].value_counts().to_dict())
