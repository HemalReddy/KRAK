"""Version 3 of the Noise list: average CNNs trained from several seeds. No clear gain, so not used.

    python noise/pick_v3.py 0 1       seeds to average; writes noise/noise_v3.csv (needs cnn_folds.py for each)
"""
import sys

import forecast as N
from pick_v2 import LENGTHS


def main():
    seeds, d = [int(s) for s in sys.argv[1:]], N.load()
    models = {m: N.judge(d, *N.cnn(d, s)) for m, s in {**{f"seed {s}": [s] for s in seeds}, "average": seeds}.items()}
    f1, _ = N.forecast(d, N.judge(d, *d.trees), models, LENGTHS)
    best = {m: v.mean(0).argmax() for m, v in f1.items()}
    for m, k in best.items():
        print(f"{m}: slip rates {dict(zip(d.names, models[m][2].round(3).tolist()))}, "
              f"best length {LENGTHS[k]}, forecast F1 {N.middle(f1[m][:, k])}")
    print("average minus version 2:", N.middle(f1["average"][:, best["average"]] - f1["seed 0"][:, best["seed 0"]]))
    N.write(d, 3, models["average"][0], LENGTHS[best["average"]])


if __name__ == "__main__":
    main()
