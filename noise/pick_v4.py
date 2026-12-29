"""Version 4 of the Noise list: trainee_03 only, because the technicians hardly slip (see patterns.py).

    python noise/pick_v4.py       writes noise/noise_v4.csv and prints the forecast (needs cnn_folds.py, seeds 0 and 1)
"""
import numpy as np

import forecast as N

LENGTHS = np.arange(100, 501, 10)
TECHNICIANS_SLIP = .001  # measured where the CNN is sure of 0 or 6: 3 of 2,771 labels


def compare(d):
    """Forecast for several guesses of how often the technicians slip. Returns the ranking and the best lengths."""
    trees, v2, both = N.judge(d, *d.trees), N.judge(d, *N.cnn(d, [0])), N.judge(d, *N.cnn(d, [0, 1]))
    models, best = {"version 2": v2, "trainee only": N.trainee_only(d, both)}, {}
    for slips in (0, .001, .003, .006):
        f1, _ = N.forecast(d, trees, models, LENGTHS, slips, tries=500)
        old, new = f1["version 2"][:, LENGTHS == 440][:, 0], f1["trainee only"]
        k = new.mean(0).argmax()
        best[slips] = LENGTHS[k]
        print(f"  technicians slip {slips:.1%}: version 2 {N.middle(old)} (really .439), trainee only"
              f" {N.middle(new[:, k])} with {LENGTHS[k]} clips, gain {N.middle(new[:, k] - old)}")
    return models["trainee only"][0], best


if __name__ == "__main__":
    d = N.load()
    chance, best = compare(d)
    N.write(d, 4, chance, best[TECHNICIANS_SLIP])
