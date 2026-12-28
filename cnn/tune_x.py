"""Teach the kept CNN brand X from its 60 clips, and save it for play.py.

    python cnn/tune_x.py       writes .cache/x60.pt

Same recipe as evaluate.py, but with all 60 clips, so nothing is left to score it on.
Its fair X score is the 5-fold one in compare.csv.
"""
import numpy as np
import torch

import evaluate as E
import train as T

if __name__ == "__main__":
    torch.set_num_threads(4)
    clips, specs, brand, y = T.load()
    known, few = (np.flatnonzero(clips.split == s) for s in ("train", "X"))
    state = torch.load(T.CACHE / "slip.pt")
    model = E.fine_tune(state, few, known, (specs, brand, y), dict(use_augment=True, slip=.03))
    torch.save(model.state_dict(), T.CACHE / "x60.pt")
