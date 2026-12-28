"""Does lining up each brand's ring pitch help the CNN learn a new brand from 60 clips?

    python cnn/align_test.py 4 4       workers, threads each; run again to carry on after a stop

Hides one brand at a time, trains on the other two, then fine-tunes on 60 clips of the hidden
brand, picked five ways. "plain" is yesterday's CNN, "aligned" the same recipe with train.align().
The hidden brand's ring pitch is measured on its 60 clips only, as it would be for X.
Writes align.csv (one row per brand and pick) and probabilities to .cache/align/.
"""
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

import evaluate as E
import train as T

OUT = T.CACHE / "align"
OPTIONS = dict(use_augment=True, slip=.03)
EPOCHS, RATE, PICKS, SHUFFLES = 12, 3e-3, 5, 3


def shifts(specs, B, groups):
    """groups: brand -> clips its ring may be measured on."""
    shift = np.zeros(len(B), int)
    for b, rows in groups.items():
        shift[B == b] = T.HOME - T.ring_band(specs, rows)
    return shift


def base(version, hidden, threads):
    """Train without one brand (or on all three, for X)."""
    out = OUT / f"{version}_{hidden}.pt"
    if out.exists():
        return
    torch.set_num_threads(threads)
    clips, specs, brand, y = T.load()
    B, tr = clips.safe_brand.values, np.flatnonzero(clips.split == "train")
    rows = tr[B[tr] != hidden]
    shift = shifts(specs, B, {b: rows[B[rows] == b] for b in np.unique(B[rows])}) if version == "aligned" else None
    torch.manual_seed(T.SEED)
    model = T.fit(T.Listener(4 if version == "aligned" else 2), specs, brand, y, rows, EPOCHS, RATE, **OPTIONS,
                  checkpoint=out.with_suffix(".resume"), shift=shift)
    torch.save(model.state_dict(), out)
    out.with_suffix(".resume").unlink()
    print("trained", version, "without", hidden, flush=True)


def tune(version, hidden, few, test, name, threads):
    """Fine-tune on a few clips of the hidden brand, then predict the test clips."""
    out = OUT / f"{version}_{hidden}_{name}.npy"
    if not out.exists():
        torch.set_num_threads(threads)
        clips, specs, brand, y = T.load()
        B, tr = clips.safe_brand.values, np.flatnonzero(clips.split == "train")
        known = tr[B[tr] != hidden]
        brand = np.where((B == hidden)[:, None], np.zeros_like(brand), brand)
        shift = None
        if version == "aligned":
            shift = shifts(specs, B, {**{b: known[B[known] == b] for b in np.unique(B[known])}, hidden: few})
        model = E.fine_tune(torch.load(OUT / f"{version}_{hidden}.pt"), few, known, (specs, brand, y), dict(OPTIONS, shift=shift))
        np.save(out, T.predict(model, specs, brand, test, shift))
    return np.load(out)


def main():
    workers, threads = int(sys.argv[1]), int(sys.argv[2])
    OUT.mkdir(exist_ok=True)
    pool = joblib.Parallel(workers)
    pool(joblib.delayed(base)(v, b, threads) for v, b in [(v, b) for b in "ABC" for v in ("aligned", "plain")] + [("aligned", "X")])
    clips, _, _, y = T.load()
    B = clips.safe_brand.values
    tr, va, xi = (np.flatnonzero(clips.split == s) for s in ("train", "validation", "X"))
    jobs = []
    for b in "ABC":
        for pick in range(PICKS):  # pick 0 is the 60 clips used yesterday
            few = np.random.default_rng(pick).choice(tr[B[tr] == b], E.FEW, replace=False)
            jobs += [(v, b, few, va[B[va] == b], f"pick{pick}") for v in ("plain", "aligned")]
    for seed in range(SHUFFLES):
        for k, (a, t) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(xi, y[xi])):
            jobs.append(("aligned", "X", xi[a], xi[t], f"shuffle{seed}_{k}"))
    got = pool(joblib.delayed(tune)(*j, threads) for j in jobs)
    rows = [dict(version=j[0], brand=j[1], pick=j[4], **T.score(p, y[j[3]])) for j, p in zip(jobs, got) if j[1] != "X"]
    for seed in range(SHUFFLES):  # score the five parts of each shuffle together: 60 clips
        part = [(p, j[3]) for j, p in zip(jobs, got) if j[1] == "X" and j[4].startswith(f"shuffle{seed}_")]
        rows.append(dict(version="aligned", brand="X", pick=f"shuffle{seed}",
                         **T.score(np.concatenate([p for p, _ in part]), y[np.concatenate([i for _, i in part])])))
    res = pd.DataFrame(rows).round(4)
    res.to_csv(T.HERE / "align.csv", index=False)
    print(res.to_string())
    print(res.groupby(["brand", "version"])[["exact", "within_one", "log_loss", "confidence_gap"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
