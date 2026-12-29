"""Teach the CNN brand X from its 60 clips, and save what play.py needs.

    python cnn/tune_x.py       writes .cache/x_both.pt, and .cache/x60.pt for average_test.py

x_both.pt, three seeds with ring pitches lined up, varied clips and the firmware, plays X; x60.pt was the first version. All 60 clips are used,
so nothing is left to score them on: the fair X scores are the 5-fold ones in align_average.csv.
Run align_average.py and "align_safes.py both" first.
"""
import numpy as np
import torch

import align_test as A
import evaluate as E
import play_safes
import train as T

def teach(bases, splits, out):
    """Fine-tune each of these CNNs on X's 60 clips, next to familiar clips from these splits. Save them for play.py."""
    clips, specs, brand, y = T.load()
    B = clips.safe_brand.values
    known, few = np.flatnonzero(clips.split.isin(splits)), np.flatnonzero(clips.split == "X")
    shift = A.shifts(specs, B, {**{b: known[B[known] == b] for b in "ABC"}, "X": few})
    brand, options = A.recipe("both", clips, specs, brand, known)
    models = [E.fine_tune(torch.load(b), few, known, (specs, brand, y), dict(options, shift=shift, seed=s)).state_dict() for s, b in enumerate(bases)]
    # How often this version hears each count as another, for a brand learnt from 60 clips.
    play_safes.simulate.HERE = A.OUT / "both"
    channel = play_safes.simulate.load()["X", "channel"]
    torch.save(dict(models=models, shift=int(shift[few[0]]), channel=torch.tensor(channel)), out)
    print("X is slid by", shift[few[0]], "bands")


if __name__ == "__main__":
    torch.set_num_threads(4)
    if not (T.CACHE / "x60.pt").exists():
        clips, specs, brand, y = T.load()
        known, few = (np.flatnonzero(clips.split == s) for s in ("train", "X"))
        model = E.fine_tune(torch.load(T.CACHE / "slip.pt"), few, known, (specs, brand, y), A.OPTIONS)
        torch.save(model.state_dict(), T.CACHE / "x60.pt")
    teach([A.OUT / f"both_X{A.tag(s)}.pt" for s in range(3)], ["train"], T.CACHE / "x_both.pt")
