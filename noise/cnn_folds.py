"""Out-of-fold CNN probabilities for the Noise list, with true and with planted labels.

    python noise/cnn_folds.py        writes noise/.cache/fold_*.npy; run again to carry on after a stop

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
import train as T  # noqa: E402

CACHE = HERE / ".cache"
EPOCHS, RATE, SLIP = 12, 3e-3, .03  # the kept version in cnn/runs.csv
# Three planted folds hold about 380 planted errors, enough to choose a cutoff, and save 40% of the time.
JOBS = [("original", k) for k in range(5)] + [("planted_like_real", k) for k in range(3)]


def folds():
    L = D.F.load_labels().query("safe_brand != 'X'").reset_index(drop=True)
    group = L.safe_brand + L.mic + L.digits_correct.astype(str)
    return L, list(StratifiedKFold(5, shuffle=True, random_state=3).split(L, group))


def fit(name, k, threads):
    out = CACHE / f"fold_{name}_{k}.npy"
    if out.exists():
        return
    torch.set_num_threads(threads)
    L, parts = folds()
    a, t = parts[k]
    y = joblib.load(HERE / "fold_probs.joblib")["labels"][name]
    specs = np.load(CACHE / "specs.npy", mmap_mode="r")
    brand = np.stack([L.safe_brand == b for b in "ABC"], 1).astype("float32")
    torch.manual_seed(T.SEED)
    resume = CACHE / f"{name}_{k}.resume"
    model = T.fit(T.Listener(), specs, brand, y, a, EPOCHS, RATE, True, SLIP, checkpoint=resume)
    np.save(out, T.predict(model, specs, brand, t))
    resume.unlink()
    print("done", name, k, flush=True)


if __name__ == "__main__":
    workers, threads = int(sys.argv[1]), int(sys.argv[2])
    CACHE.mkdir(exist_ok=True)
    L, parts = folds()
    assert (L.recording_id.values == joblib.load(HERE / "fold_probs.joblib")["ids"]).all()
    if not (CACHE / "specs.npy").exists():
        print(D.make(L, CACHE / "part.npy"), flush=True)
        (CACHE / "part.npy").replace(CACHE / "specs.npy")
    joblib.Parallel(workers)(joblib.delayed(fit)(n, k, threads) for n, k in JOBS)
