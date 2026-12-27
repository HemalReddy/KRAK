"""Train one version of the CNN listener and score it on the validation clips.

    python cnn/train.py plain
    python cnn/train.py augment --augment
    python cnn/train.py soft --augment --slip 0.03

Every run adds a line to runs.csv, good or bad. Weights and probabilities go to .cache/.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
BATCH, SEED = 64, 0


def load():
    clips = pd.read_csv(CACHE / "clips.csv")
    specs = np.load(CACHE / "specs.npy", mmap_mode="r")  # read from disk as needed; memory is tight
    brand = np.stack([clips.safe_brand == b for b in "ABC"], 1).astype("float32")  # X is all zeros: "unknown"
    return clips, specs, brand, clips.digits_correct.values


class Listener(nn.Module):
    """About 243,000 weights. Shapes are (channels, pitch bands, time frames)."""

    def __init__(self):
        super().__init__()

        def look(i, o, size, shrink):  # find small patterns
            return nn.Conv2d(i, o, size, shrink, size // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU()

        self.see = nn.Sequential(
            *look(2, 16, 5, (2, 1)),                       # edges: onsets, ringing lines -> 16, 48, 157
            *look(16, 32, 3, 1), nn.MaxPool2d((2, 2)),     # a click with its ring        -> 32, 24, 78
            *look(32, 48, 3, 1), nn.MaxPool2d((2, 1)))     # larger shapes                -> 48, 12, 78
        self.squeeze = nn.Conv2d(48, 96, (12, 1))           # all pitches of one moment        -> 96, 78
        self.brand = nn.Linear(3, 96, bias=False)           # nudges each feature by brand; unknown brand = no nudge
        self.listen = nn.Sequential(                        # compare each moment with those around it
            nn.BatchNorm1d(96), nn.ReLU(), nn.Conv1d(96, 96, 9, padding=4, bias=False), nn.BatchNorm1d(96), nn.ReLU(),
            nn.Conv1d(96, 96, 9, padding=8, dilation=2, bias=False), nn.BatchNorm1d(96), nn.ReLU())
        self.answer = nn.Sequential(nn.Dropout(.3), nn.Linear(192, 7))

    def forward(self, x, brand):
        x = self.squeeze(self.see(x)).squeeze(2) + self.brand(brand)[:, :, None]
        x = self.listen(x)
        # The average over time acts like a count of clicks; the maximum says whether something happened at all.
        return self.answer(torch.cat([x.mean(2), x.amax(2)], 1))


def to_float(specs, i):
    return torch.from_numpy(specs[np.sort(i)]).float() / 50 - .2  # dB/10, with background near 0


def augment(x, rng):
    """Small changes that leave the count alone, so the network can't memorise exact pictures."""
    loud = (x.mean((1, 2)) > .25).numpy()  # frames where something is happening
    for k in range(len(x)):
        t = np.flatnonzero(loud[k])
        first, last = (t[0], t[-1]) if len(t) else (10, x.shape[3] - 11)
        # Slide up to 64 ms, but never push a sound off either end.
        s = int(rng.integers(-min(8, max(first - 2, 0)), min(8, max(x.shape[3] - 3 - last, 0)) + 1))
        if s:
            x[k] = torch.roll(x[k], s, 2)
    x *= torch.from_numpy(rng.uniform(.85, 1.15, (len(x), 1, 1, 1)).astype("float32"))
    return x + .15 * torch.randn_like(x)


def targets(y, slip):
    """slip > 0 admits that a label may be one count off, so the network isn't forced to believe every label."""
    t = torch.nn.functional.one_hot(y, 7).float()
    if slip:
        near = torch.nn.functional.pad(t, (1, 1))
        near = near[:, 2:] + near[:, :-2]
        t = (1 - slip) * t + slip * near / near.sum(1, keepdim=True)
    return t


def fit(model, specs, brand, y, rows, epochs, rate, use_augment=False, slip=0., weight=None, checkpoint=None):
    """weight: how often each row is drawn, relative to the others. checkpoint: file to save to and resume from."""
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    steps = len(rows) // BATCH if len(rows) > BATCH else 1
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=epochs * steps, pct_start=.2)
    first = 0
    if checkpoint and checkpoint.exists():
        c = torch.load(checkpoint, weights_only=False)
        model.load_state_dict(c["model"]), opt.load_state_dict(c["opt"]), plan.load_state_dict(c["plan"])
        rng, first = c["rng"], c["epoch"]
        torch.set_rng_state(c["torch_rng"])  # same random numbers as if it had never stopped
    model.train()
    for e in range(first, epochs):
        order, total, t0 = rng.permutation(rows) if weight is None else rng.choice(rows, len(rows), p=weight / weight.sum()), 0, time.time()
        for s in range(steps):
            i = np.sort(order[s * BATCH:(s + 1) * BATCH])
            x = to_float(specs, i)
            if use_augment:
                x = augment(x, rng)
            # Hide the brand now and then, so the network can also cope with an unknown one.
            b = torch.from_numpy(brand[i] * (rng.random((len(i), 1)) > .15)).float()
            loss = nn.functional.cross_entropy(model(x, b), targets(torch.from_numpy(y[i]), slip))
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
            total += loss.item()
        if checkpoint:
            print(f"epoch {e + 1}: loss {total / steps:.3f}, {time.time() - t0:.0f} s", flush=True)
            part = checkpoint.with_suffix(".part")  # write aside first, so a crash can't spoil the last good save
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), rng=rng, epoch=e + 1, torch_rng=torch.get_rng_state()), part)
            part.replace(checkpoint)
    return model


def predict(model, specs, brand, rows):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(to_float(specs, rows[k:k + 200]), torch.from_numpy(brand[rows[k:k + 200]])).softmax(1).numpy()
                               for k in range(0, len(rows), 200)])


def score(p, y):
    d, conf = abs(p.argmax(1) - y), p.max(1)
    bins = np.minimum((conf * 10).astype(int), 9)
    gap = sum(abs(conf[bins == b].mean() - (d[bins == b] == 0).mean()) * (bins == b).mean() for b in np.unique(bins))
    return dict(exact=(d == 0).mean(), within_one=(d <= 1).mean(), log_loss=-np.log(np.maximum(p[np.arange(len(y)), y], 1e-6)).mean(), confidence_gap=gap)


def main():
    torch.set_num_threads(8)
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--slip", type=float, default=0.)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--rate", type=float, default=3e-3)
    a = ap.parse_args()
    clips, specs, brand, y = load()
    tr, va = (np.flatnonzero(clips.split == s) for s in ("train", "validation"))
    torch.manual_seed(SEED)
    t0, model, resume = time.time(), Listener(), CACHE / f"{a.name}.resume"
    fit(model, specs, brand, y, tr, a.epochs, a.rate, a.augment, a.slip, checkpoint=resume)
    p = predict(model, specs, brand, va)
    torch.save(model.state_dict(), CACHE / f"{a.name}.pt")
    np.save(CACHE / f"{a.name}_val.npy", p)
    resume.unlink()  # finished, so the partial save is no longer needed
    row = dict(vars(a), seed=SEED, minutes=round((time.time() - t0) / 60, 1), **{k: round(float(v), 4) for k, v in score(p, y[va]).items()})
    new = not (HERE / "runs.csv").exists()
    with open(HERE / "runs.csv", "a", newline="") as f:
        w = csv.DictWriter(f, row)
        if new:
            w.writeheader()
        w.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
