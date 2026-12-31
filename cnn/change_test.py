"""Try changes to the CNN, one at a time and then together, with four seeds against the four before.

    python cnn/change_test.py varied 4 4         workers, threads each; run again to carry on after a stop
    python cnn/change_test.py firmware 4 4
    python cnn/change_test.py both 4 4
    python cnn/change_test.py long 4 4

  varied     mix in background from other clips and hide small patches
  firmware   tell the CNN which firmware the safe runs (hidden now and then, like the brand)
  long       both, plus a third picture with a 100 ms window (run data.py long first); compared with both

Scored on validation clips labelled by the two technicians, whose labels are almost clean.
Needs slide_test.py first, for the four before. Adds to change.csv: every seed alone, and the average of the four.
"""
import sys

import joblib
import numpy as np
import pandas as pd
import torch

import train as T

OUT, SEEDS, END = T.CACHE / "change", range(4), 128  # frame 128 is 1.02 s
FACTS = pd.concat([pd.read_csv(T.HERE.parent / f"krak_dataset/{f}/labels.csv")
                   for f in ("train", "brand_x_examples")]).set_index("recording_id")


def tails(clips, specs, known):
    """The last 0.2 s of the clips in rows "known", where there are no clicks: they stop by about 0.93 s.
    A clip is left out if the detector hears even a faint click after 0.95 s. Same mics stay together."""
    d = joblib.load(T.HERE.parent / "baseline/features_cache.joblib")["clicks"]
    late = d[(d["jump"] >= 6) & (d.time > .95)].recording_id
    rows = np.random.default_rng(0).permutation(known[~clips.recording_id.iloc[known].isin(late).values])
    rows = rows[np.argsort(clips.mic.values[rows], kind="stable")]
    parts = (torch.from_numpy(specs[i, :, :, END:END + 26]).float() / 50 - .2 for i in rows)
    # Every piece gets its background at the usual level.
    return torch.stack([(x - x.median(2, keepdim=True).values + T.QUIET).half() for x in parts])


def with_firmware(clips, brand):
    firmware = FACTS.firmware[clips.recording_id].values
    return np.c_[brand, firmware == 1.4, firmware == 2.0].astype("float32")


def fit(name, seed, threads):
    out = OUT / f"{name}_{seed}.pt"
    if not out.exists():
        torch.set_num_threads(threads)
        clips, specs, brand, y = T.load("specs3" if name == "long" else "specs")
        if name != "varied":
            brand = with_firmware(clips, brand)
        rows = np.flatnonzero(clips.split == "train")
        torch.manual_seed(seed)
        model = T.fit(T.Listener(specs.shape[1], brand.shape[1]), specs, brand, y, rows, 12, 3e-3, True, .03,
                      checkpoint=out.with_suffix(".resume"), seed=seed,
                      tails=tails(clips, specs, rows) if name != "firmware" else None)
        np.save(out.with_suffix(".npy"), T.predict(model, specs, brand, np.flatnonzero(clips.split == "validation")))
        torch.save(model.state_dict(), out)
        out.with_suffix(".resume").unlink()
        print("trained", name, seed, flush=True)
    return np.load(out.with_suffix(".npy"))


def main():
    name, workers, threads = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    OUT.mkdir(exist_ok=True)
    new = np.stack(joblib.Parallel(workers)(joblib.delayed(fit)(name, s, threads) for s in SEEDS))
    before = "change/both" if name == "long" else "slide/still"
    old = np.stack([np.load(T.CACHE / f"{before}_{s}.npy") for s in SEEDS])
    clips = pd.read_csv(T.CACHE / "clips.csv").query("split == 'validation'")
    y, clean = clips.digits_correct.values, (FACTS.technician[clips.recording_id] != "trainee_03").values
    phone, a = (clips.mic == "phone").values, (clips.safe_brand == "A").values
    kinds = (clips.safe_brand + "_" + clips.mic).values
    rows, rng = [], np.random.default_rng(0)
    for group, i in dict(all=clean, phone=clean & phone, A_phone=clean & phone & a, with_trainee=clean | True,
                         **{k: clean & (kinds == k) for k in np.unique(kinds) if name == "long" and k != "A_phone"}).items():
        for version, p in (("current", old), (name, new)):
            for seed in SEEDS:
                rows.append(dict(change=name, clips=group, version=version, model=f"seed {seed}",
                                 **T.score(p[seed][i], y[i])))
            rows.append(dict(change=name, clips=group, version=version, model="average", **T.score(p.mean(0)[i], y[i])))
        t, n = y[i], np.arange(i.sum())
        exact, loss = ((f(new.mean(0)[i]) * 1. - f(old.mean(0)[i]))
                       for f in (lambda p: p.argmax(1) == t, lambda p: -np.log(p[n, t])))
        draws = rng.integers(0, len(n), (2000, len(n)))
        for what, d in (("exact", exact), ("log loss", loss)):
            print(f"{group}: averages, {name} minus current, {what} {d.mean():+.4f}, 95% range",
                  np.percentile(d[draws].mean(1), [2.5, 97.5]).round(4))
    res, path = pd.DataFrame(rows).astype({"log_loss": float}).round(4), T.HERE / "change.csv"
    if path.exists():
        res = pd.concat([pd.read_csv(path).query("change != @name"), res])
    res.to_csv(path, index=False)
    res = res[res.change == name].assign(kind=lambda d: np.where(d.model == "average", "average", "single"))
    print(res.groupby(["clips", "kind", "version"],
                      sort=False)[["exact", "within_one", "log_loss"]].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
