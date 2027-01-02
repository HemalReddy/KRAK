"""Train one version of the CNN listener and score it on the validation clips.

    python cnn/train.py plain
    python cnn/train.py augment --augment
    python cnn/train.py slip --augment --slip 0.03

Later scripts look for these three names. Every version has a line in runs.csv, good or bad.
Weights and probabilities go to .cache/.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
BATCH, SEED = 64, 0
QUIET, HOME, TAIL = .8, 48, slice(91, 96)  # background level; where align() puts the ring; bands 6.3 to 7.6 kHz


def load(pictures="specs"):
    """pictures: "specs", or "specs3" for three per clip (see data.py)."""
    clips = pd.read_csv(CACHE / "clips.csv")
    specs = np.load(CACHE / f"{pictures}.npy", mmap_mode="r")  # read from disk as needed; memory is tight
    brand = np.stack([clips.safe_brand == b for b in "ABC"], 1).astype("float32")  # X is all zeros: "unknown"
    return clips, specs, brand, clips.digits_correct.values


class Listener(nn.Module):
    """About 243,000 weights. Shapes are (channels, pitch bands, time frames)."""

    def __init__(self, channels=2, facts=3):
        super().__init__()

        def look(i, o, size, shrink):  # find small patterns
            return nn.Conv2d(i, o, size, shrink, size // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU()

        self.see = nn.Sequential(
            *look(channels, 16, 5, (2, 1)),                       # edges: onsets, ringing lines -> 16, 48, 157
            *look(16, 32, 3, 1), nn.MaxPool2d((2, 2)),     # a click with its ring        -> 32, 24, 78
            *look(32, 48, 3, 1), nn.MaxPool2d((2, 1)))     # larger shapes                -> 48, 12, 78
        self.squeeze = nn.Conv2d(48, 96, (12, 1))           # all pitches of one moment        -> 96, 78
        self.brand = nn.Linear(facts, 96, bias=False)       # nudges each feature by brand (and firmware); unknown = no nudge
        self.listen = nn.Sequential(                        # compare each moment with those around it
            nn.BatchNorm1d(96), nn.ReLU(), nn.Conv1d(96, 96, 9, padding=4, bias=False), nn.BatchNorm1d(96), nn.ReLU(),
            nn.Conv1d(96, 96, 9, padding=8, dilation=2, bias=False), nn.BatchNorm1d(96), nn.ReLU())
        self.answer = nn.Sequential(nn.Dropout(.3), nn.Linear(192, 7))

    def moments(self, x, brand):
        """96 numbers for each of 78 moments, 16 ms apart."""
        return self.listen(self.squeeze(self.see(x)).squeeze(2) + self.brand(brand)[:, :, None])

    def forward(self, x, brand):
        x = self.moments(x, brand)
        # The average over time acts like a count of clicks; the maximum says whether something happened at all.
        return self.answer(torch.cat([x.mean(2), x.amax(2)], 1))


class Counter(Listener):
    """The same network, but its answer is built by counting instead of picking one of seven classes.

    Every moment gets the chance that a real tick starts there. Going through the moments in order, the chance
    of having counted k ticks so far is: k before and no tick now, or k - 1 before and a tick now.
    """

    def __init__(self, channels=2, facts=3):
        super().__init__(channels, facts)
        self.answer = nn.Sequential(nn.Dropout(.3), nn.Conv1d(96, 1, 1))
        nn.init.constant_(self.answer[1].bias, -3.)  # start at about 4 ticks a clip, not at 39

    def forward(self, x, brand):
        tick = self.answer(self.moments(x, brand)).sigmoid()  # clips, 1, moments
        count = nn.functional.one_hot(torch.zeros(len(x), dtype=torch.long), 7).float()  # surely 0 so far
        for t in tick.unbind(2):
            count = count * (1 - t) + nn.functional.pad(count, (1, 0))[:, :7] * t
        # More than 6 can't happen, so that share is dropped; the softmax that follows makes the rest add up to 1.
        return count.clamp(min=1e-7).log()


def to_float(specs, i):
    """Pictures of rows i in rising order, so i has to be sorted already to match its labels.
    The unit is 10 dB, and the background sits at QUIET (.8), not at 0."""
    return torch.from_numpy(specs[np.sort(i)]).float() / 50 - .2


def ring_band(specs, rows):
    """The pitch band where a brand rings loudest, from sound alone (no labels needed)."""
    loud = np.percentile(specs[np.sort(rows), 1], 97, axis=2).mean(0)  # per band, the loudest 3% of the time
    return int(np.convolve(loud, np.ones(3), "same").argmax())


def align(x, shift):
    """Slide each clip's pitch axis by shift bands, so every brand rings at band HOME.

    The 6.8 kHz tail has the same pitch for every brand, so it is cut out of the slid pictures
    and kept at its true place in two extra channels.
    """
    out = torch.full((len(x), 4, *x.shape[2:]), QUIET)
    out[:, 2:, TAIL] = x[:, :, TAIL]
    x = x.clone()
    x[:, :, TAIL] = QUIET
    for k, d in enumerate(shift):
        lo, hi = max(0, d), min(x.shape[2], x.shape[2] + d)
        out[k, :2, lo:hi] = x[k, :, lo - d:hi - d]
    return out


def slide(x, room, rng):
    """Move each clip earlier or later, but only as far as its quiet edges allow (see data.quiet_edges)."""
    steps = rng.integers(-room[:, 0], room[:, 1] + 1)
    for k, d in enumerate(steps):
        x[k] = torch.roll(x[k], int(d), 2)
    return steps


def mix(x, tails, rng):
    """Add background noise from other clips to half of the clips, up to 1.5 times their own.

    tails are pieces of sound without clicks (see change_test.py). Seven in a row, from clips with the
    same mic, are joined to cover a whole clip. Loudness is in dB, so it is turned into power to add up.
    """
    for k in np.flatnonzero(rng.random(len(x)) < .5):
        first, share = rng.integers(len(tails) - 7), rng.uniform(0, 1.5)
        noise = torch.cat(list(tails[first:first + 7]), 2)[:, :, :x.shape[3]].float()
        x[k] = torch.log10((10 ** (x[k] - QUIET) + share * 10 ** (noise - QUIET)) / (1 + share)) + QUIET


def patch(x, rng, high=16, wide=24):
    """Hide two small patches per clip. A click covers more bands than a patch, so part of it always shows."""
    for clip in x:
        for _ in range(2):
            h, w = rng.integers(1, high + 1), rng.integers(1, wide + 1)
            band, frame = rng.integers(x.shape[2] - h + 1), rng.integers(x.shape[3] - w + 1)
            clip[:, band:band + h, frame:frame + w] = QUIET


def augment(x, rng, room=None, tails=None):
    """Small changes that leave the count alone, so the network can't memorise exact pictures.

    Leave room as None: sliding clips in time was tested with four seeds and didn't help (slide.csv).
    The first versions meant to slide clips but never did, because of a bug.
    """
    if room is not None:
        slide(x, room, rng)
    if tails is not None:
        mix(x, tails, rng)
        patch(x, rng)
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


def fit(model, specs, brand, y, rows, epochs, rate, use_augment=False, slip=0., weight=None, checkpoint=None, shift=None,
        room=None, seed=SEED, tails=None):
    """Train on these rows.

    weight       how often each row is drawn, relative to the others
    checkpoint   file to save to after every epoch, and to resume from
    shift        bands to slide each clip's pitch by, see align()
    room         how far each clip may slide in time, see slide()
    tails        click-free background to mix in, see mix()
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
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
        order = rng.permutation(rows) if weight is None else rng.choice(rows, len(rows), p=weight / weight.sum())
        total, t0 = 0, time.time()
        for s in range(steps):
            i = np.sort(order[s * BATCH:(s + 1) * BATCH])
            x = to_float(specs, i)
            if use_augment:
                x = augment(x, rng, None if room is None else room[i], tails)
            if shift is not None:
                x = align(x, shift[i])
            # Hide the brand now and then, so the network can also cope with an unknown one. Same for the firmware, if given.
            show = rng.random((len(i), 1 if brand.shape[1] == 3 else 2)) > .15
            b = torch.from_numpy(brand[i] * show[:, [0, 0, 0, 1, 1][:brand.shape[1]]]).float()
            loss = nn.functional.cross_entropy(model(x, b), targets(torch.from_numpy(y[i]), slip))
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
            total += loss.item()
        if checkpoint:
            print(f"epoch {e + 1}: loss {total / steps:.3f}, {time.time() - t0:.0f} s", flush=True)
            part = checkpoint.with_suffix(".part")  # write aside first, so a crash can't spoil the last good save
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), rng=rng, epoch=e + 1,
                            torch_rng=torch.get_rng_state()), part)
            part.replace(checkpoint)
    return model


def predict(model, specs, brand, rows, shift=None):
    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(rows), 200):
            i = rows[k:k + 200]
            x = to_float(specs, i)
            if shift is not None:
                x = align(x, shift[i])
            out.append(model(x, torch.from_numpy(brand[i])).softmax(1).numpy())
    return np.concatenate(out)


def score(p, y):
    d, conf = abs(p.argmax(1) - y), p.max(1)
    bins = np.minimum((conf * 10).astype(int), 9)
    gap = sum(abs(conf[bins == b].mean() - (d[bins == b] == 0).mean()) * (bins == b).mean() for b in np.unique(bins))
    loss = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-6)).mean()  # confident mistakes cost the most
    return dict(exact=(d == 0).mean(), within_one=(d <= 1).mean(), log_loss=loss, confidence_gap=gap)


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
    row = dict(vars(a), seed=SEED, minutes=round((time.time() - t0) / 60, 1),
               **{k: round(float(v), 4) for k, v in score(p, y[va]).items()})
    table = pd.DataFrame([row])
    if (HERE / "runs.csv").exists():  # a version trained again replaces its old line
        old = pd.read_csv(HERE / "runs.csv")
        table = pd.concat([old[old.name != a.name], table])
    table.to_csv(HERE / "runs.csv", index=False)
    print(row)


if __name__ == "__main__":
    main()
