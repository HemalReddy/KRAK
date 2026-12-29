"""Out-of-fold CNN probabilities for the Noise list, with true and with planted labels.

    python noise/cnn_folds.py 4 4 0           workers, threads each, seed; run again to carry on after a stop
    python noise/cnn_folds.py 4 4 0 both      the same with the two changes from cnn/change_test.py

Writes noise/.cache/fold_*.npy. Version 2 used seed 0; versions 3 and 4 average seeds 0 and 1.

Same folds and same planted errors as fit_folds.py, so the CNN and the trees can be compared.
All 20,000 A/B/C clips are used, the baseline's test clips included, because the list has to
cover them. These models are for the Noise list only and are never used as the listener.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cnn"))
import data as D  # noqa: E402  (also puts baseline/ on the path)
import change_test as C  # noqa: E402
import train as T  # noqa: E402

CACHE = HERE / ".cache"
EPOCHS, RATE, SLIP = 12, 3e-3, .03  # the kept version in cnn/runs.csv
# Three planted folds hold about 380 planted errors, enough to choose a cutoff, and save 40% of the time.
JOBS = [("original", k) for k in range(5)] + [("planted_like_real", k) for k in range(3)]


def folds():
    L = D.F.load_labels().query("safe_brand != 'X'").reset_index(drop=True)
    group = L.safe_brand + L.mic + L.digits_correct.astype(str)
    return L, list(StratifiedKFold(5, shuffle=True, random_state=3).split(L, group))


def saved(name, k, seed, recipe=""):
    if recipe:
        return CACHE / f"fold_{recipe}_{name}_{k}_seed{seed}.npy"
    return CACHE / (f"fold_{name}_{k}.npy" if seed == 0 else f"fold_{name}_{k}_seed{seed}.npy")


def fit(name, k, threads, seed, recipe):
    out = saved(name, k, seed, recipe)
    if out.exists():
        return
    torch.set_num_threads(threads)
    L, parts = folds()
    a, t = parts[k]
    y = joblib.load(HERE / "fold_probs.joblib")["labels"][name]
    specs = np.load(CACHE / "specs.npy", mmap_mode="r")
    brand = np.stack([L.safe_brand == b for b in "ABC"], 1).astype("float32")
    tails = None
    if recipe == "both":
        brand, tails = C.with_firmware(L, brand), C.tails(L, specs, a)
    torch.manual_seed(seed)
    resume = out.with_suffix(".resume")
    model = T.fit(T.Listener(facts=brand.shape[1]), specs, brand, y, a, EPOCHS, RATE, True, SLIP, checkpoint=resume,
                  seed=seed, tails=tails)
    np.save(out, T.predict(model, specs, brand, t))
    resume.unlink()
    print("done", name, k, "seed", seed, recipe, flush=True)


if __name__ == "__main__":
    workers, threads, seed = map(int, sys.argv[1:4])
    recipe = sys.argv[4] if len(sys.argv) > 4 else ""
    CACHE.mkdir(exist_ok=True)
    L, parts = folds()
    assert (L.recording_id.values == joblib.load(HERE / "fold_probs.joblib")["ids"]).all()
    if not (CACHE / "specs.npy").exists():
        print(D.make(L, CACHE / "part.npy"), flush=True)
        (CACHE / "part.npy").replace(CACHE / "specs.npy")
    joblib.Parallel(workers)(joblib.delayed(fit)(n, k, threads, seed, recipe) for n, k in JOBS)
