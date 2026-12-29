"""The final CNNs: the chosen recipe, trained on the training and validation clips together.

    python cnn/final.py train 4 4      workers, threads each; run again to carry on after a stop
    python cnn/final.py check          once, when they are trained: score them on the 2,999 test clips

Everything is fixed in advance: the "both" recipe from change_test.py, 12 epochs, seeds 0 to 3 for A, B
and C, and seeds 0 to 2 with ring pitches lined up for X, fine-tuned on X's 60 clips as in tune_x.py.
play.py uses the ones for A, B and C if its MODELS setting is "final". The models before stay where they were.

The rule, also fixed before looking: use the final models unless they are clearly worse on the test clips
labelled by the technicians, meaning that the whole 95% range of their extra log loss is above zero.
Nothing may be tuned on the answer. The test clips were used before for the baseline, and the Noise
models in noise/ trained on them. No model that plays safes ever did.

Result: better on the test clips, so used for A, B and C. But X's five-fold check got worse than in
align_average.csv (80.6 -> 72.8% exact), so play.py keeps the X models it had.
"""
import sys

import joblib
import numpy as np
import pandas as pd
import torch

import align_test as A
import change_test as C
import evaluate as E
import train as T
import tune_x

OUT = T.CACHE / "final"
JOBS = [("abc", s) for s in range(4)] + [("x_base", s) for s in range(3)]


def data():
    clips, specs, brand, y = T.load()
    return clips, specs, C.with_firmware(clips, brand), y, np.flatnonzero(clips.split != "X"), np.flatnonzero(clips.split == "X")


def ring_shift(clips, specs, known, few):
    B = clips.safe_brand.values
    return A.shifts(specs, B, {**{b: known[B[known] == b] for b in "ABC"}, "X": few})


def fit(name, seed, threads):
    out = OUT / f"{name}_{seed}.pt"
    if out.exists():
        return
    torch.set_num_threads(threads)
    clips, specs, facts, y, known, few = data()
    x = name == "x_base"
    torch.manual_seed(seed)
    model = T.fit(T.Listener(4 if x else 2, 5), specs, facts, y, known, A.EPOCHS, A.RATE, **A.OPTIONS, tails=C.tails(clips, specs, known),
                  shift=ring_shift(clips, specs, known, few) if x else None, checkpoint=out.with_suffix(".resume"), seed=seed)
    torch.save(model.state_dict(), out)
    out.with_suffix(".resume").unlink()
    print("trained", name, seed, flush=True)


def x_fold(shuffle, k, seed, threads):
    """X five-fold, as in align_average.py: learn X from 48 of its clips, answer for the other 12."""
    torch.set_num_threads(threads)
    clips, specs, facts, y, known, xs = data()
    few, test = [xs[i] for i in list(A.StratifiedKFold(5, shuffle=True, random_state=shuffle).split(xs, y[xs]))[k]]
    shift = ring_shift(clips, specs, known, few)
    options = dict(A.OPTIONS, tails=C.tails(clips, specs, known), shift=shift, seed=seed)
    model = E.fine_tune(torch.load(OUT / f"x_base_{seed}.pt"), few, known, (specs, facts, y), options)
    return T.predict(model, specs, facts, test, shift), y[test]


def train(workers, threads):
    OUT.mkdir(exist_ok=True)
    pool = joblib.Parallel(workers)
    pool(joblib.delayed(fit)(*job, threads) for job in JOBS)
    if not (OUT / "x.pt").exists():
        tune_x.teach([OUT / f"x_base_{s}.pt" for s in range(3)], ("train", "validation"), OUT / "x.pt")
    for shuffle in range(A.SHUFFLES):
        got = pool(joblib.delayed(x_fold)(shuffle, k, s, threads) for k in range(5) for s in range(3))
        p = np.concatenate([np.mean([got[3 * k + s][0] for s in range(3)], 0) for k in range(5)])
        print("X five-fold, only to see that nothing broke:", T.score(p, np.concatenate([got[3 * k][1] for k in range(5)])))


def check():
    noise = T.HERE.parent / "noise"  # the only place with pictures of the test clips
    L = C.FACTS.loc[joblib.load(noise / "fold_probs.joblib")["ids"]]
    split = pd.read_csv(T.HERE.parent / "baseline/split.csv").set_index("recording_id").split
    rows = np.flatnonzero(split[L.index] == "test")
    L, specs = L.iloc[rows], np.load(noise / ".cache/specs.npy", mmap_mode="r")[rows]
    facts = np.c_[[L.safe_brand == b for b in "ABC"] + [L.firmware == f for f in (1.4, 2.0)]].T.astype("float32")
    y, clean, p = L.digits_correct.values, (L.technician != "trainee_03").values, {}
    for version, path in dict(current="change/both", final="final/abc").items():
        each = []
        for s in range(4):
            model = T.Listener(facts=5)
            model.load_state_dict(torch.load(T.CACHE / f"{path}_{s}.pt"))
            each.append(T.predict(model, specs, facts, np.arange(len(L))))
        p[version] = np.mean(each, 0)
    res = pd.DataFrame([dict(clips=name, brand=b, version=v, n=i.sum(), **T.score(q[i], y[i])) for name, who in dict(technicians=clean, all=clean | True).items()
                        for b in ("all", *"ABC") for i in [who & ((L.safe_brand.values == b) | (b == "all"))] for v, q in p.items()])
    res.astype({"log_loss": float}).round(4).to_csv(T.HERE / "final.csv", index=False)
    print(res.round(4).to_string())
    n = np.arange(len(y))
    worse = (np.log(p["current"][n, y]) - np.log(p["final"][n, y]))[clean]
    low, high = np.percentile(worse[np.random.default_rng(0).integers(0, len(worse), (2000, len(worse)))].mean(1), [2.5, 97.5])
    print(f"Extra log loss of the final models, technician clips: {worse.mean():+.4f}, 95% range {low:+.4f} to {high:+.4f}")
    print("Clearly worse: keep the current models" if low > 0 else "Not clearly worse: use the final models")


if __name__ == "__main__":
    train(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "train" else check()
