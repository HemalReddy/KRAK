"""Version 5 of the Noise list: trainee_03 only, from the improved CNN (more varied clips, firmware known).

    python noise/pick_v5.py 0        one set of CNNs; writes noise/noise_v5.csv if it beats version 4
    python noise/pick_v5.py 0 1      two sets averaged; writes noise/noise_v6.csv if it beats version 5

Needs cnn_folds.py for seeds 0 and 1, and with "both" for each seed given here.
New here: technician labels count as clean. How sure the CNN should be is fitted on them alone, and
the slip rate on the trainee alone.
"""
import sys

import numpy as np
import pandas as pd

import forecast as N
from pick_v4 import LENGTHS, TECHNICIANS_SLIP

V4_LENGTH = 260


def judge(d, p, q):
    """As forecast.judge, but the technicians' labels are taken as right."""
    p, q = p.copy(), q.copy()
    for g in np.unique(d.group):
        own, clean = d.group == g, (d.group == g) & ~d.trainee
        sharpen = N.sharpness(p[clean], d.y[clean])
        p[own], q[own[d.some]] = N.power(p[own], sharpen), N.power(q[own[d.some]], sharpen)

    def odds(p, y):  # chance of the written label if it is right, and if it is a slip
        i = np.arange(len(y))
        return pd.DataFrame(dict(right=p[i, y], slip=(p @ N.SLIP)[i, y]))
    rate = N.rate(odds(p, d.y)[d.trainee])
    right = odds(p, d.y).right[~d.trainee]
    print(f"  log loss on technician clips {-np.log(right).mean():.4f}; trainee slip rate {rate:.3f}")

    def chance(o):
        return (rate * o.slip / ((1 - rate) * o.right + rate * o.slip)).values
    return chance(odds(p, d.y)), chance(odds(q, d.planted))


def main():
    seeds, d = [int(s) for s in sys.argv[1:]], N.load()
    old = N.cnn(d, [0, 1])
    models = {"version 4": N.judge(d, *old), "version 4's CNNs, new correction": judge(d, *old),
              "improved": judge(d, *N.cnn(d, seeds[:1], "both"))}
    if len(seeds) > 1:
        models["improved, averaged"] = judge(d, *N.cnn(d, seeds, "both"))
    models = {m: N.trainee_only(d, model) for m, model in models.items()}
    trees, best = N.judge(d, *d.trees), {}
    for slips in (0, TECHNICIANS_SLIP, .003):
        f1, _ = N.forecast(d, trees, models, LENGTHS, slips)
        v4 = f1["version 4"][:, LENGTHS == V4_LENGTH][:, 0]
        print(f"technicians slip {slips:.1%}")
        for m, v in f1.items():
            k = np.flatnonzero(LENGTHS == V4_LENGTH)[0] if m == "version 4" else v.mean(0).argmax()
            print(f"  {m}: {N.middle(v[:, k])} with {LENGTHS[k]} clips, gain over version 4 {N.middle(v[:, k] - v4)}")
            if slips == TECHNICIANS_SLIP:
                best[m] = LENGTHS[k], np.median(v[:, k] - v4)
    (_, before), (length, gain) = [best[m] for m in list(best)[-2:]]  # the newest list against the one before it
    if gain > (before if len(seeds) > 1 else 0):
        N.write(d, 4 + len(seeds), models[list(best)[-1]][0], length)


if __name__ == "__main__":
    main()
