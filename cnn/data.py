"""Turn clips into pictures of sound (spectrograms) for the CNN.

    python cnn/data.py        writes specs.npy and clips.csv to cnn/.cache (ignored by git)
    python cnn/data.py long   writes specs3.npy (0.8 GB), only needed for "change_test.py long"

Needs baseline/features.py first.

Each clip becomes two pictures on the same time and pitch grid, because one window can't do both:
  channel 0: 10 ms window, sharp in time, to keep close clicks apart
  channel 1: 40 ms window, sharp in pitch, to hear how high a click rings
specs3.npy adds a third:
  channel 2: 100 ms window, sharper still. Clicks that don't count ring 3 to 6% higher, which for
             brand A is only about 6 Hz, and on the phone there is no other good clue
             Tested with four seeds (long, in change.csv): no real gain, so it isn't used
The 2,999 test clips are left out, so nothing in this folder can use them by accident.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "baseline"
sys.path.insert(0, str(BASE))
import features as F  # noqa: E402

CACHE = HERE / ".cache"
FS, HOP, WINDOWS, FFT = 16000, 128, (160, 640), 2048  # one frame every 8 ms
LONG = (*WINDOWS, 1600)
BANDS, LOW, HIGH = 96, 110, 7900


def filters():
    """Overlapping triangles, evenly spaced in pitch like piano keys (about 4.5% apart)."""
    freqs = np.fft.rfftfreq(FFT, 1 / FS)
    edges = np.geomspace(LOW, HIGH, BANDS + 2)
    up = (freqs - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - freqs) / (edges[2:] - edges[1:-1])[:, None]
    f = np.maximum(0, np.minimum(up, down)) + 1e-9
    return torch.tensor(f / f.sum(1, keepdims=True), dtype=torch.float32)


def pictures(waves, bank, windows=WINDOWS):
    """(clips, samples) -> (clips, windows, bands, frames), loudness in dB above each band's own background."""
    out = []
    for w in windows:
        s = torch.stft(waves, FFT, HOP, w, torch.hann_window(w), return_complex=True, pad_mode="constant").abs() ** 2
        db = 10 * torch.log10(bank @ s + 1e-10)
        out.append(db - db.median(2, keepdim=True).values)
    return torch.stack(out, 1)


def to_bytes(p):
    """-10 to 41 dB stored as 0 to 255: fine enough, and small enough to keep in memory."""
    return ((p + 10) * 5).clamp(0, 255).round().byte().numpy()


def make(L, path, windows=WINDOWS):
    """Write one uint8 picture per row of L to path."""
    bank, specs = filters(), None
    for i in range(0, len(L), 200):
        rows = L.iloc[i:i + 200]
        waves = torch.tensor(np.stack([F.tf.read(f, r) for f, r in zip(rows.folder, rows.recording_id)]),
                             dtype=torch.float32)
        p = pictures(waves, bank, windows)
        if specs is None:
            specs = np.lib.format.open_memmap(path, "w+", np.uint8, (len(L), *p.shape[1:]))
        specs[i:i + 200] = to_bytes(p)
    specs.flush()
    return specs.shape


def clicks(folder, rid, brand, mic):
    """Frames of the first and last click, from the detector in explore/, which works on the sound itself."""
    t = [c["time"] * FS / HOP for c in F.tf.measure(F.tf.read(folder, rid), brand, mic) if c["jump"] >= 6]
    return (t[0], t[-1]) if t else (80, 80)


def quiet_edges(L, specs, most=8):
    """How many frames (8 ms each) every clip can slide earlier and later without losing a sound.

    Both the picture and the click detector must agree that an edge is quiet, with 2 frames to spare.
    """
    heard = np.array(joblib.Parallel(4)(joblib.delayed(clicks)(*r)
                                        for r in L[["folder", "recording_id", "safe_brand", "mic"]].values))
    room = np.zeros((len(L), 2), int)
    for k in range(len(L)):
        level = np.sort(specs[k, 0], 0)[-5:].mean(0)  # the loudest five bands of each frame
        t = np.r_[np.flatnonzero(level > np.median(level) + 10), heard[k]]  # 10 = 2 dB above the clip's usual level
        room[k] = t.min() - 2, specs.shape[3] - 3 - t.max()
    return room.clip(0, most)


def main():
    L = F.load_labels()
    split = pd.read_csv(BASE / "split.csv").set_index("recording_id").split
    L["split"] = L.recording_id.map(split).fillna("X")
    L = L[L.split != "test"].reset_index(drop=True)
    CACHE.mkdir(exist_ok=True)
    if sys.argv[1:] == ["long"]:
        print(make(L, CACHE / "specs3.npy", LONG))
    else:
        print(make(L, CACHE / "specs.npy"), L.split.value_counts().to_dict())
        L.to_csv(CACHE / "clips.csv", index=False)


if __name__ == "__main__":
    main()
