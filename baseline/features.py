"""Turn each clip into one row of numbers a model can learn from.

    python baseline/features.py      makes split.csv and features_cache.joblib

Two versions are made of every clip:
  "mic"    the click detector knows which microphone was used
  "nomic"  it does not, in case official runs don't tell us
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "explore"))
import tick_features as tf  # noqa: E402  the click detector from the last step

SEED, SLOTS = 11, 12
MICS = tf.MICS
# Measurements kept for each click, in time order, so a model can use "click 1", "click 2"...
PER_CLICK = ["time", "gap", "jump", "ring_db", "duration", "tail_db", "tail_bg", "pitch_abs", "pitch_rel", "height"]
# Broad bands watched over time. They can show sounds the click detector misses.
WATCH = [(60, 500), (500, 1000), (1000, 2000), (2000, 2800), (2800, 4000), (4000, 6000), (6650, 6950)]
WATCH_SOS = [tf.bandpass(*z) for z in WATCH]
BLOCK = 800  # 50 ms


def load_labels():
    t = pd.read_csv(tf.DATA / "train/labels.csv").assign(folder="train")
    x = pd.read_csv(tf.DATA / "brand_x_examples/labels.csv").assign(folder="brand_x_examples")
    # technician and firmware are left out: technician could teach labelling habits.
    return pd.concat([t, x], ignore_index=True)[["recording_id", "folder", "safe_brand", "mic", "digits_correct"]]


def click_features(clicks, brand):
    """Counts plus the first 12 clicks in time order. Missing clicks are NaN."""
    f = {}
    c = pd.DataFrame(clicks, columns=["time", "jump", "height", "high_height", "ring_db", "duration",
                                      "tail_db", "tail_bg", "pitch"]).astype(float)
    # Pitch relative to the middle of the brand's band, so brands are comparable.
    lo, hi = tf.BANDS[brand][0]
    c["pitch_abs"] = np.log2(c.pitch / np.sqrt(lo * hi))
    for th in (6, 8, 10, 12, 14):
        k = c[c["jump"] >= th]
        f[f"clicks_{th}"] = len(k)
        for tail in (3, 5):
            f[f"tailfree{tail}_{th}"] = int((k.tail_db < tail).sum())
    c = c[c["jump"] >= 6].reset_index(drop=True)
    # Pitch relative to this clip's own lowest clicks: wrong clicks tend to ring higher.
    c["pitch_rel"] = c.pitch_abs - (c.pitch_abs.quantile(.25) if len(c) else 0)
    c["gap"] = c.time.diff()
    # "How many clicks fall in each range" is easy for a linear model to use.
    for name, edges in {"pitch_abs": [-.2, -.1, -.05, 0, .05, .1, .2], "pitch_rel": [0, .03, .06, .1, .15, .25],
                        "tail_db": [1, 3, 5, 9], "time": [.2, .35, .5, .65, .8], "duration": [5, 10, 20, 40, 70]}.items():
        for i, n in enumerate(np.histogram(c[name], [-np.inf, *edges, np.inf])[0]):
            f[f"n_{name}_{i}"] = n
    for name in ("pitch_abs", "time", "duration", "tail_db", "gap"):
        f[f"mean_{name}"], f[f"sd_{name}"] = c[name].mean(), c[name].std()
    for i in range(SLOTS):
        for name in PER_CLICK:
            f[f"c{i + 1}_{name}"] = c[name].iloc[i] if i < len(c) else np.nan
    return f


def energy_features(a):
    f = {}
    for (lo, hi), sos in zip(WATCH, WATCH_SOS):
        e = tf.energy(sos, a)
        db = 10 * np.log10(tf.mean_in(e, np.arange(0, len(a), BLOCK), BLOCK) + 1e-11)
        for i, v in enumerate(db - np.median(db)):  # relative, so clip loudness cancels
            f[f"e{lo}_{i}"] = v
    return f


def work(rows):
    out = []
    for folder, rid, brand, mic in rows:
        a = tf.read(folder, rid)
        e = energy_features(a)
        known = tf.measure(a, brand, mic)
        # Without the mic we can only use the first ring band, which every mic picks up best.
        blind = tf.measure(a, brand, "phone")
        out.append((dict(click_features(known, brand), **e), dict(click_features(blind, brand), **e),
                    [dict(d, recording_id=rid) for d in known]))
    return out


def make_split(labels):
    """70/15/15, with the same mix of brand, mic and label in every part. X stays out."""
    abc = labels[labels.safe_brand != "X"]
    rng, part = np.random.default_rng(SEED), pd.Series("train", index=abc.index)
    for _, g in abc.groupby(["safe_brand", "mic", "digits_correct"]):
        i = rng.permutation(g.index)
        n = round(len(i) * .15)
        part[i[:n]], part[i[n:2 * n]] = "test", "validation"
    return abc.assign(split=part)[["recording_id", "safe_brand", "mic", "digits_correct", "split"]]


def main():
    labels = load_labels()
    if not (HERE / "split.csv").exists():  # never reshuffle once made
        make_split(labels).to_csv(HERE / "split.csv", index=False)
    rows = labels[["folder", "recording_id", "safe_brand", "mic"]].values.tolist()
    with ProcessPoolExecutor(max(1, min(10, (os.cpu_count() or 2) - 4))) as ex:
        res = [r for p in ex.map(work, [rows[i:i + 100] for i in range(0, len(rows), 100)]) for r in p]
    joblib.dump(dict(labels=labels, mic=pd.DataFrame([r[0] for r in res]).astype("f4"),
                     nomic=pd.DataFrame([r[1] for r in res]).astype("f4"),
                     clicks=pd.DataFrame([c for r in res for c in r[2]])), HERE / "features_cache.joblib", compress=1)
    print(len(res), "clips", len(res[0][0]), "features")


if __name__ == "__main__":
    main()
