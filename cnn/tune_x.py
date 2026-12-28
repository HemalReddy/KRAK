"""Teach the CNN brand X from its 60 clips, and save what play.py needs.

    python cnn/tune_x.py       writes .cache/x_aligned.pt, and .cache/x60.pt for average_test.py

x_aligned.pt, with ring pitches lined up, plays X; x60.pt was the first version. All 60 clips are used,
so nothing is left to score them on: the fair X scores are the 5-fold ones in align.csv.
Run align_test.py and align_safes.py first.
"""
import numpy as np
import torch

import align_test as A
import evaluate as E
import play_safes
import train as T

if __name__ == "__main__":
    torch.set_num_threads(4)
    clips, specs, brand, y = T.load()
    B = clips.safe_brand.values
    known, few = (np.flatnonzero(clips.split == s) for s in ("train", "X"))
    if not (T.CACHE / "x60.pt").exists():
        model = E.fine_tune(torch.load(T.CACHE / "slip.pt"), few, known, (specs, brand, y), A.OPTIONS)
        torch.save(model.state_dict(), T.CACHE / "x60.pt")
    shift = A.shifts(specs, B, {**{b: known[B[known] == b] for b in "ABC"}, "X": few})
    model = E.fine_tune(torch.load(A.OUT / "aligned_X.pt"), few, known, (specs, brand, y), dict(A.OPTIONS, shift=shift))
    # How often this version hears each count as another, for a brand learnt from 60 clips.
    play_safes.simulate.HERE = A.OUT / "aligned"
    channel = play_safes.simulate.load()["X", "channel"]
    torch.save(dict(model=model.state_dict(), shift=int(shift[few[0]]), channel=torch.tensor(channel)), T.CACHE / "x_aligned.pt")
    print("X is slid by", shift[few[0]], "bands")
