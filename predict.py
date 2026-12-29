"""Count the ticks in a folder of recordings.

    python predict.py FOLDER info.csv      writes predictions.csv, with the columns file and ticks

info.csv needs one line per recording, because the CNNs listen differently to each brand:
  file         name of the WAV
  safe_brand   A, B, C or X
  firmware     1.4 or 2.0; leave it empty if it isn't known, which costs a little accuracy
The recordings must be like the dataset's: 1.25 s, 16 kHz, 16 bit, one channel.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "cnn"))
from ears import Ears  # noqa: E402


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    names = sorted(p.name for p in Path(sys.argv[1]).glob("*.wav"))
    info = pd.read_csv(sys.argv[2])
    if not {"file", "safe_brand"} <= set(info) or info.file.duplicated().any():
        raise SystemExit("info.csv needs the columns file and safe_brand (and firmware if known), one line per recording.")
    info = info.set_index("file").reindex(names)
    unknown = info.index[~info.safe_brand.isin(list("ABCX"))]
    if not names or len(unknown):
        raise SystemExit(f"{len(names)} recordings, {len(unknown)} without a brand A, B, C or X in info.csv: "
                         f"{unknown[:5].tolist()}")
    ears = Ears()
    ticks = [int(ears.hear((Path(sys.argv[1]) / n).read_bytes(), info.loc[n]).argmax()) for n in names]
    pd.DataFrame(dict(file=names, ticks=ticks)).to_csv("predictions.csv", index=False)
    print(f"Wrote predictions.csv for {len(names)} recordings")


if __name__ == "__main__":
    main()
