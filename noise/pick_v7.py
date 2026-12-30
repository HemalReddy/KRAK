"""Version 7 of the Noise list: version 6 with CNNs that also learnt from official run 1.

    python noise/pick_v7.py      writes noise/noise_v7.csv if its forecast beats version 6

Needs cnn_folds.py with "both" and "run1", each for seeds 0 and 1. The clips of run 1 are only learnt
from. Hemal reports that learning from them is allowed.
"""
import numpy as np

import forecast as N
from pick_v4 import LENGTHS, TECHNICIANS_SLIP
from pick_v5 import judge


def main():
    d = N.load()
    sets = {"version 5": ([0], "both"), "version 6": ([0, 1], "both"),
            "one set with run 1": ([0], "run1"), "version 7": ([0, 1], "run1")}
    models = {m: N.trainee_only(d, judge(d, *N.cnn(d, *s))) for m, s in sets.items()}
    f1, _ = N.forecast(d, N.judge(d, *d.trees), models, LENGTHS, TECHNICIANS_SLIP)
    best = {m: v.mean(0).argmax() for m, v in f1.items()}
    v6 = f1["version 6"][:, best["version 6"]]
    for m, v in f1.items():
        own = v[:, best[m]]
        print(f"{m}: forecast F1 {N.middle(own)} with {LENGTHS[best[m]]} clips, gain over version 6 {N.middle(own - v6)}")
    if np.median(f1["version 7"][:, best["version 7"]] - v6) > 0:
        N.write(d, 7, models["version 7"][0], LENGTHS[best["version 7"]])


if __name__ == "__main__":
    main()
