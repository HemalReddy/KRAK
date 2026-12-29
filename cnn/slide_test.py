"""Does really sliding clips in time help? The first version never moved one, because of a bug.
Answer: no. The difference is smaller than the spread between seeds.

    python cnn/slide_test.py check     quick check that clips move and that no click is cut off
    python cnn/slide_test.py 4 4       workers, threads each; run again to carry on after a stop

Trains the kept recipe with and without the slide, four seeds each, and scores the validation
clips. Writes slide.csv. The seeds show how much of a difference could be luck.
"""
import sys

import joblib
import numpy as np
import pandas as pd
import torch

import data as D
import train as T

OUT = T.CACHE / "slide"
SEEDS, EPOCHS, RATE = 4, 12, 3e-3


def room():
    path = OUT / "room.npy"
    if not path.exists():
        OUT.mkdir(exist_ok=True)
        clips, specs, _, _ = T.load()
        np.save(path, D.quiet_edges(clips, specs))
    return np.load(path)


def check():
    clips, specs, _, _ = T.load()
    i = np.sort(np.random.default_rng(1).choice(np.flatnonzero(clips.split == "train"), 2000, replace=False))
    first, last = np.array([D.clicks(*r) for r in clips.loc[i, ["folder", "recording_id", "safe_brand", "mic"]].values]).T
    x, far = T.to_float(specs, i), room()[i]
    y = x.clone()
    steps = T.slide(y, far, np.random.default_rng(0))
    assert all(torch.equal(torch.roll(a, int(d), 2), b) for a, b, d in zip(x, y, steps))
    # Test the farthest slide each clip could ever get, not just the ones drawn here.
    cut = (first - far[:, 0] < 0) | (last + far[:, 1] > x.shape[3] - 1)
    print(f"moved {(steps != 0).mean():.0%} of clips, {abs(steps).mean() * 8:.0f} ms on average; "
          f"clicks that could be cut off: {cut.sum()}")
    assert (steps != 0).mean() > .8 and not cut.any()


def run(move, seed, threads):
    name = f"{'slide' if move else 'still'}_{seed}"
    out = OUT / f"{name}.npy"
    if out.exists():
        return
    torch.set_num_threads(threads)
    clips, specs, brand, y = T.load()
    tr, va = (np.flatnonzero(clips.split == s) for s in ("train", "validation"))
    torch.manual_seed(seed)
    resume = OUT / f"{name}.resume"
    model = T.fit(T.Listener(), specs, brand, y, tr, EPOCHS, RATE, True, .03, checkpoint=resume,
                  room=room() if move else None, seed=seed)
    torch.save(model.state_dict(), OUT / f"{name}.pt")
    np.save(out, T.predict(model, specs, brand, va))
    resume.unlink()
    print("done", name, flush=True)


def main():
    workers, threads = int(sys.argv[1]), int(sys.argv[2])
    check()
    np.save(OUT / "still_0.npy", np.load(T.CACHE / "slip_val.npy"))  # the kept version is this run
    joblib.Parallel(workers)(joblib.delayed(run)(m, s, threads) for s in range(SEEDS) for m in (True, False))
    clips, _, _, y = T.load()
    va = np.flatnonzero(clips.split == "validation")
    B, rows = clips.safe_brand.values[va], []
    for move in ("still", "slide"):
        for seed in range(SEEDS):
            p = np.load(OUT / f"{move}_{seed}.npy")
            for b in ("all", *"ABC"):
                g = (B == b) | (b == "all")
                rows.append(dict(version=move, seed=seed, brand=b, **T.score(p[g], y[va][g])))
    res = pd.DataFrame(rows).round(4)
    res.to_csv(T.HERE / "slide.csv", index=False)
    print(res[res.brand == "all"].to_string())
    print(res.groupby(["brand", "version"])[["exact", "log_loss", "confidence_gap"]]
          .agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else main()
