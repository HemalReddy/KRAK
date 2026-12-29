"""Version 2 of the Noise list: rank with the CNN instead of the trees.

    python noise/pick_v2.py       writes noise/noise_v2.csv (needs cnn_folds.py 4 4 0)

Version 1 trusted the method's own guess of its F1 (0.40), but it really scored 0.291, so the
forecast now comes from planted errors (see forecast.py). Also tries mixing the CNN with the trees.
"""
import numpy as np

import forecast as N

LENGTHS = np.arange(50, 1001, 10)


def main():
    d = N.load()
    cnn, models = N.cnn(d, [0]), {}
    for share in (0, .5, 1):  # of the CNN, the rest being trees
        models[share] = N.judge(d, *(share * c + (1 - share) * t for c, t in zip(cnn, d.trees)))
        chance, _, rates = models[share]
        print(f"CNN share {share}: slip rates {dict(zip(d.names, rates.round(3).tolist()))}, about {chance.sum():.0f} wrong")
    f1, real = N.forecast(d, models[0], models, LENGTHS)
    print("Real errors implied by version 1's score:", N.middle(real).round())
    k = f1[1].mean(0).argmax()
    for share, v in f1.items():
        print(f"CNN share {share}: forecast F1 at length {LENGTHS[k]}", N.middle(v[:, k]))
    print("Forecast by length:", dict(zip(LENGTHS[::5].tolist(), f1[1].mean(0)[::5].round(3).tolist())))
    N.write(d, 2, models[1][0], LENGTHS[k])


if __name__ == "__main__":
    main()
