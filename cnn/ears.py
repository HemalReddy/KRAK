"""The seven CNNs of the player, ready to hear a recording. Used by play.py and predict.py."""
import io
import json

import numpy as np
import torch
from scipy.io import wavfile

import data as D
import train as T


class Ears:
    def __init__(self, folder="weights"):
        """weights/ is made by train_player.py, weights_run1/ by official.py,
        weights_run2/ by official2.py and weights_run3/ by official3.py."""
        self.name, folder = folder, T.HERE.parent / folder
        # Several CNNs hear every clip, and their answers are averaged: four for A, B and C, three for X.
        self.models = [T.Listener(2, 5) for _ in range(4)]
        self.x_models = [T.Listener(4, 5) for _ in range(3)]  # these line up ring pitches, which suits X
        for name, models in (("abc", self.models), ("x", self.x_models)):
            for s, m in enumerate(models):
                m.load_state_dict(torch.load(folder / f"{name}_{s}.pt"))
        tables = json.loads((folder / "tables.json").read_text())
        self.x_shift, self.prior, self.heard_as = np.array([tables["x_shift"]]), tables["prior"], tables["heard_as"]
        self.bank = D.filters()

    def hear(self, wav, info):
        """Probability of 0 to 6 ticks. info: safe_brand, and firmware if it is known."""
        rate, a = wavfile.read(io.BytesIO(wav))
        if rate != D.FS or a.shape != (20000,) or a.dtype != np.int16:
            raise SystemExit(f"Unexpected recording: {rate} Hz, {a.shape}, {a.dtype}. The CNN needs 1.25 s at 16 kHz.")
        x = D.to_bytes(D.pictures(torch.tensor(a[None] / 32768, dtype=torch.float32), self.bank))
        facts = [info["safe_brand"] == b for b in "ABC"] + [str(info.get("firmware")) == f for f in ("1.4", "2.0")]
        facts, one = np.array([facts], "float32"), np.arange(1)
        if facts[0, :3].any():
            return np.mean([T.predict(m, x, facts, one)[0] for m in self.models], 0)
        return np.mean([T.predict(m, x, facts, one, self.x_shift)[0] for m in self.x_models], 0)
