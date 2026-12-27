"""Plot one clip labelled 3 for each of brands A, B, C and X.

Run from anywhere:  python explore/plot_first_clips.py
Only reads the dataset; writes explore/first_clips.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import spectrogram

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "krak_dataset"
LABEL = 3
# Same recording conditions for every brand, so differences between the
# pictures are less likely to come from the microphone or room.
SAME = {"mic": "lab_condenser", "room": "test_booth", "firmware": "2.0"}

labels = pd.concat(
    [pd.read_csv(DATA / d / "labels.csv", dtype={"firmware": str}).assign(folder=d)
     for d in ("train", "brand_x_examples")])


def pick(brand):
    """First clip of this brand with the label, in matching conditions."""
    rows = labels[(labels.safe_brand == brand) & (labels.digits_correct == LABEL)]
    # Relax conditions one at a time (firmware, room, mic) if nothing matches.
    for keep in (["mic", "room", "firmware"], ["mic", "room"], ["mic"], []):
        match = rows
        for col in keep:
            match = match[match[col] == SAME[col]]
        # trainee labels may be less reliable, so avoid them
        match = match[~match.technician.str.startswith("trainee")]
        if len(match):
            return match.iloc[0]
    raise SystemExit(f"No clip labelled {LABEL} for brand {brand}")


clips = []
for brand in "ABCX":
    row = pick(brand)
    rate, x = wavfile.read(DATA / row.folder / "recordings" / f"{row.recording_id}.wav")
    x = x / 32768  # 16-bit integers -> -1..1
    f, t, s = spectrogram(x, rate, nperseg=256, noverlap=192)  # 16 ms windows, 4 ms steps
    clips.append((row, rate, x, f, t, 10 * np.log10(s + 1e-14)))

peak = max(np.abs(c[2]).max() for c in clips) * 1.05
top = max(c[5].max() for c in clips)  # one shared loudness scale
blues = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#86b6ef", "#2a78d6", "#0d2f5e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "text.color": "#0b0b0b",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})

fig, axes = plt.subplots(8, 1, figsize=(12, 17), sharex=True, layout="constrained",
                         facecolor="#fcfcfb", height_ratios=[1, 1.5] * 4)
for i, (row, rate, x, f, t, db) in enumerate(clips):
    wave_ax, spec_ax = axes[2 * i], axes[2 * i + 1]
    wave_ax.plot(np.arange(len(x)) / rate, x, color="#2a78d6", lw=0.6)
    wave_ax.set(ylim=(-peak, peak), ylabel="Amplitude")
    wave_ax.set_title(f"Brand {row.safe_brand}  |  {row.recording_id}  |  label: {row.digits_correct}"
                      f"   ({row.mic}, {row.room}, fw {row.firmware}, {row.technician})",
                      loc="left", fontweight="bold")
    wave_ax.spines[["top", "right"]].set_visible(False)
    image = spec_ax.pcolormesh(t, f / 1000, db, cmap=blues, vmin=top - 70, vmax=top,
                               shading="nearest", rasterized=True)
    spec_ax.set_ylabel("Frequency (kHz)")
axes[-1].set(xlabel="Time (seconds)", xlim=(0, 1.25), xticks=np.arange(0, 1.3, 0.1))
fig.colorbar(image, ax=axes[1::2], label="Power density (dB, same scale for all clips)", shrink=0.4)
fig.savefig(HERE / "first_clips.png", dpi=130)
for c in clips:
    print(c[0].drop("folder").to_dict())
