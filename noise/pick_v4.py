"""Version 4 of the Noise list: trainee_03 only, because the technicians hardly slip (see patterns.py).

    python noise/pick_v4.py       writes noise/noise_v4.csv and prints the forecast
"""
import numpy as np
import pandas as pd

import find_noise as N
from patterns import load, trainee_only

TECHNICIANS_SLIP = .001  # measured where the CNN is sure of 0 or 6: 3 of 2,771 labels

L, _ = load()
chance, best = trainee_only(L)
flagged = L.iloc[np.argsort(-chance)[:best[TECHNICIANS_SLIP]]]
assert flagged.index.is_unique and flagged.trainee.all()
flagged.index.to_series().to_csv(N.HERE / "noise_v4.csv", index=False, header=["recording_id"])
print(f"Wrote {len(flagged)} IDs;", ", ".join(f"{flagged.index.isin(pd.read_csv(N.HERE / f'noise_v{v}.csv').recording_id).sum()} also in version {v}" for v in (1, 2, 3)))
print("By brand", flagged.safe_brand.value_counts().to_dict(), "by mic", flagged.mic.value_counts().to_dict())
