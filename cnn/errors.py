"""What does the averaged CNN still get wrong?

    python cnn/errors.py       writes errors.txt (needs slide_test.py)

Only validation clips labelled by the two technicians are used: their labels are almost all right
(see noise/patterns.py), so a miss here is the CNN's own mistake. Counts and gaps between clicks
come from the click detector, which is not perfect itself.
"""
from contextlib import redirect_stdout

import joblib
import numpy as np
import pandas as pd
import torch

import train as T


def main():
    clips, specs, brand, y = T.load()
    facts = pd.read_csv(T.HERE.parent / "krak_dataset/train/labels.csv").set_index("recording_id")
    clips = clips.join(facts[["technician", "firmware", "room"]], on="recording_id")
    va = np.flatnonzero(clips.split == "validation")
    each = np.stack([np.load(T.CACHE / f"slide/still_{s}.npy") for s in range(4)])
    clean = clips.technician.values[va] != "trainee_03"
    V, p, t = clips.iloc[va][clean].copy(), each.mean(0)[clean], y[va][clean]
    print("All validation clips:", {k: round(v, 3) for k, v in T.score(each.mean(0), y[va]).items()})
    print("Technician clips:    ", {k: round(v, 3) for k, v in T.score(p, t).items()}, len(t))
    for n in (1, 2, 4):
        s = [T.score(each[list(k)].mean(0)[clean], t)
             for k in {1: [(0,), (1,), (2,), (3,)], 2: [(0, 1), (2, 3), (0, 2), (1, 3)], 4: [range(4)]}[n]]
        print(f"  {n} averaged: exact {np.mean([a['exact'] for a in s]):.3f}, log loss {np.mean([a['log_loss'] for a in s]):.3f}")

    d = joblib.load(T.HERE.parent / "baseline/features_cache.joblib")
    m = d["mic"].set_index(d["labels"].recording_id).loc[V.recording_id]
    times = m[[f"c{k}_time" for k in range(1, 13)]].values * 1000
    gap = np.nanmin(np.diff(times, axis=1), 1)
    V["exact"], V["off"], V["loss"] = p.argmax(1) == t, p.argmax(1) - t, -np.log(np.maximum(p[np.arange(len(t)), t], 1e-6))
    V["clicks"] = np.clip(m.clicks_8.values, 0, 11)
    V["wrong_clicks"] = np.clip(m.clicks_8.values - t, -2, 5)
    V["closest_ms"] = pd.cut(gap, [0, 30, 45, 60, 90, 2000])
    V["faintest_db"] = pd.qcut(np.nanmin(m[[f"c{k}_jump" for k in range(1, 13)]].values, 1), 4)
    for by in (["safe_brand"], ["mic"], ["safe_brand", "mic"], ["firmware"], ["safe_brand", "firmware"], ["room"],
               ["digits_correct"],
               ["clicks"], ["wrong_clicks"], ["closest_ms"], ["faintest_db"]):
        g = V.groupby(by, observed=True)
        out = g.agg(clips=("exact", "size"), exact=("exact", "mean"), log_loss=("loss", "mean"),
                    too_low=("off", lambda v: (v < 0).mean()), too_high=("off", lambda v: (v > 0).mean()))
        out["share_of_misses"] = g.exact.apply(lambda v: (~v).sum()) / (~V.exact).sum()
        print(out.round(3).to_string(), "\n")

    # Does it know its training clips much better than new ones? Then size or time won't help, data or noise would.
    torch.set_num_threads(2)
    tr = np.flatnonzero((clips.split == "train") & (clips.technician != "trainee_03"))
    tr = np.sort(np.random.default_rng(0).choice(tr, 2000, replace=False))
    for name in ("slip.pt", "slide/still_1.pt"):
        model = T.Listener()
        model.load_state_dict(torch.load(T.CACHE / name))
        for part, rows in (("training", tr), ("validation", va[clean])):
            print(name, part, {k: round(v, 3) for k, v in T.score(T.predict(model, specs, brand, rows), y[rows]).items()})


if __name__ == "__main__":
    with open(T.HERE / "errors.txt", "w") as out, redirect_stdout(out):
        main()
