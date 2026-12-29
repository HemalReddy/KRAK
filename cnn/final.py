"""The one check on the 2,999 test clips: are the final CNNs for A, B and C better than the ones before?

    python cnn/final.py       needs change_test.py both, and noise/cnn_folds.py for pictures of the test clips

"current" learnt from the training clips, "final" (weights/) from the validation clips too. The recipe, the
seeds and this rule were fixed before training: use the final ones unless they are clearly worse on the clips
labelled by the technicians, meaning that the whole 95% range of their extra log loss is above zero.
Nothing may be tuned on the answer. The test clips were used before for the baseline, and the Noise
models in noise/ trained on them. No model that plays safes ever did.

Result: better, so used. The same was tried for X, but its five-fold check got worse than in
align_average.csv (80.6 -> 72.8% exact, commit 88b0230), so X still learns from the training clips only.
"""
import joblib
import numpy as np
import pandas as pd
import torch

import change_test as C
import train as T

ROOT = T.HERE.parent


def main():
    noise = ROOT / "noise"  # the only place with pictures of the test clips
    L = C.FACTS.loc[joblib.load(noise / "fold_probs.joblib")["ids"]]
    split = pd.read_csv(ROOT / "baseline/split.csv").set_index("recording_id").split
    rows = np.flatnonzero(split[L.index] == "test")
    L, specs = L.iloc[rows], np.load(noise / ".cache/specs.npy", mmap_mode="r")[rows]
    facts = np.c_[[L.safe_brand == b for b in "ABC"] + [L.firmware == f for f in (1.4, 2.0)]].T.astype("float32")
    y, clean, p = L.digits_correct.values, (L.technician != "trainee_03").values, {}
    for version, path in dict(current=T.CACHE / "change/both", final=ROOT / "weights/abc").items():
        each = []
        for s in range(4):
            model = T.Listener(facts=5)
            model.load_state_dict(torch.load(f"{path}_{s}.pt"))
            each.append(T.predict(model, specs, facts, np.arange(len(L))))
        p[version] = np.mean(each, 0)
    rows = []
    for name, who in dict(technicians=clean, all=clean | True).items():
        for b in ("all", *"ABC"):
            i = who & ((L.safe_brand.values == b) | (b == "all"))
            rows += [dict(clips=name, brand=b, version=v, n=i.sum(), **T.score(q[i], y[i])) for v, q in p.items()]
    res = pd.DataFrame(rows).astype({"log_loss": float}).round(4)
    res.to_csv(T.HERE / "final.csv", index=False)
    print(res.to_string())
    n = np.arange(len(y))
    worse = (np.log(p["current"][n, y]) - np.log(p["final"][n, y]))[clean]
    draws = np.random.default_rng(0).integers(0, len(worse), (2000, len(worse)))
    low, high = np.percentile(worse[draws].mean(1), [2.5, 97.5])
    print(f"Extra log loss of the final models, technician clips: {worse.mean():+.4f}, 95% range {low:+.4f} to {high:+.4f}")
    print("Clearly worse: keep the current models" if low > 0 else "Not clearly worse: use the final models")


if __name__ == "__main__":
    main()
