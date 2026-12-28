"""Turn clips into pictures of sound (spectrograms) for the CNN.

    python cnn/data.py        writes cnn/.cache/specs.npy and clips.csv (both ignored by git)

Each clip becomes two pictures on the same time and pitch grid, because one window can't do both:
  channel 0: 10 ms window, sharp in time, to keep close clicks apart
  channel 1: 40 ms window, sharp in pitch, to hear how high a click rings
The 2,999 test clips are left out, so nothing in this folder can use them by accident.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "baseline"
sys.path.insert(0, str(BASE))
import features as F  # noqa: E402

CACHE = HERE / ".cache"
FS, HOP, WINDOWS, FFT = 16000, 128, (160, 640), 2048  # one frame every 8 ms
BANDS, LOW, HIGH = 96, 110, 7900


def filters():
    """Overlapping triangles, evenly spaced in pitch like piano keys (about 4.5% apart)."""
    freqs = np.fft.rfftfreq(FFT, 1 / FS)
    edges = np.geomspace(LOW, HIGH, BANDS + 2)
    up = (freqs - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - freqs) / (edges[2:] - edges[1:-1])[:, None]
    f = np.maximum(0, np.minimum(up, down)) + 1e-9
    return torch.tensor(f / f.sum(1, keepdims=True), dtype=torch.float32)


def pictures(waves, bank):
    """(clips, samples) -> (clips, 2, bands, frames), loudness in dB above each band's own background."""
    out = []
    for w in WINDOWS:
        s = torch.stft(waves, FFT, HOP, w, torch.hann_window(w), return_complex=True, pad_mode="constant").abs() ** 2
        db = 10 * torch.log10(bank @ s + 1e-10)
        out.append(db - db.median(2, keepdim=True).values)
    return torch.stack(out, 1)


def to_bytes(p):
    """-10 to 41 dB stored as 0 to 255: fine enough, and small enough to keep in memory."""
    return ((p + 10) * 5).clamp(0, 255).round().byte().numpy()


def make(L, path):
    """Write one uint8 picture per row of L to path."""
    bank, specs = filters(), None
    for i in range(0, len(L), 200):
        rows = L.iloc[i:i + 200]
        waves = torch.tensor(np.stack([F.tf.read(f, r) for f, r in zip(rows.folder, rows.recording_id)]), dtype=torch.float32)
        p = pictures(waves, bank)
        if specs is None:
            specs = np.lib.format.open_memmap(path, "w+", np.uint8, (len(L), *p.shape[1:]))
        specs[i:i + 200] = to_bytes(p)
    specs.flush()
    return specs.shape


def main():
    L = F.load_labels()
    split = pd.read_csv(BASE / "split.csv").set_index("recording_id").split
    L["split"] = L.recording_id.map(split).fillna("X")
    L = L[L.split != "test"].reset_index(drop=True)
    CACHE.mkdir(exist_ok=True)
    print(make(L, CACHE / "specs.npy"), L.split.value_counts().to_dict())
    L.to_csv(CACHE / "clips.csv", index=False)


if __name__ == "__main__":
    main()
