"""Compare a trained version with the baseline trees, then test it on new brands and on X.

    python cnn/evaluate.py augment --augment      give the same options the version was trained with

Needs search/clip_probs.py first.
Writes compare.csv and .cache/clip_probs.joblib, which has the layout the safe simulator reads.
The fine-tuning recipe below was fixed before looking at any X result.
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

import train as T

ROOT = T.HERE.parent
P = [f"p{t}" for t in range(7)]
FEW, REPLAY, TUNE_EPOCHS, TUNE_RATE = 60, 1920, 5, 5e-4


def fine_tune(state, few, known, data, options):
    """Half of each batch is the few new clips, half is familiar ones so old skills aren't forgotten."""
    specs, brand, y = data
    model = T.Listener(state["see.0.weight"].shape[1], state["brand.weight"].shape[1])
    model.load_state_dict(state)
    old = np.random.default_rng(T.SEED).choice(known, REPLAY, replace=False)
    rows = np.r_[few, old]
    weight = np.r_[np.full(len(few), .5 / len(few)), np.full(len(old), .5 / len(old))]
    return T.fit(model, specs, brand, y, rows, TUNE_EPOCHS, TUNE_RATE, weight=weight, **options)


def main():
    torch.set_num_threads(8)
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--slip", type=float, default=0.)
    a = ap.parse_args()
    options = dict(use_augment=a.augment, slip=a.slip)
    runs = pd.read_csv(T.HERE / "runs.csv").set_index("name").loc[a.name]
    clips, specs, brand, y = T.load()
    data, B = (specs, brand, y), clips.safe_brand.values
    tr, va, xi = (np.flatnonzero(clips.split == s) for s in ("train", "validation", "X"))
    state = torch.load(T.CACHE / f"{a.name}.pt")
    trees = joblib.load(ROOT / "search/clip_probs.joblib")
    old, rows, pools = trees["table"], [], []

    def add(test, model, p, i, mics=True):
        for b in np.unique(B[i]):
            for m in ["all", *(np.unique(clips.mic) if mics else [])]:
                g = (B[i] == b) & ((clips.mic.values[i] == m) | (m == "all"))
                rows.append(dict(test=test, model=model, brand=b, mic=m, clips=g.sum(), **T.score(p[g], y[i][g])))
        rows.append(dict(test=test, model=model, brand="all", mic="all", clips=len(i), **T.score(p, y[i])))

    def keep(pool, p, i):
        pools.append(pd.DataFrame(p, columns=P).assign(pool=pool, recording_id=clips.recording_id.values[i],
                                                       mic=clips.mic.values[i], label=y[i]))

    def tree_probs(pool, i):
        return old[old.pool == pool].set_index("recording_id").loc[clips.recording_id.values[i], P].values

    p = np.load(T.CACHE / f"{a.name}_val.npy")
    add("validation", "cnn", p, va)
    add("validation", "trees", np.concatenate([tree_probs(b, va[B[va] == b]) for b in "ABC"]),
        np.concatenate([va[B[va] == b] for b in "ABC"]))
    for b in "ABC":
        keep(b, p[B[va] == b], va[B[va] == b])

    # A brand it never saw. The brand input is blank, because it means nothing to the network yet.
    blank = np.zeros_like(brand)
    for b in "ABC":
        t0 = time.time()
        others, own, test = tr[B[tr] != b], tr[B[tr] == b], va[B[va] == b]
        hidden = np.where((B == b)[:, None], blank, brand)
        torch.manual_seed(T.SEED)
        model = T.fit(T.Listener(), specs, hidden, y, others, int(runs.epochs), float(runs.rate), **options)
        few = np.random.default_rng(0).choice(own, FEW, replace=False)  # the same 60 clips the trees were given
        tuned = fine_tune(model.state_dict(), few, others, (specs, hidden, y), options)
        for pool, m in (("new", model), ("new60", tuned)):
            q = T.predict(m, specs, hidden, test)
            add(pool, "cnn", q, test, mics=False)
            add(pool, "trees", tree_probs(f"{pool}:{b}", test), test, mics=False)
            keep(f"{pool}:{b}", q, test)
        print(b, f"{time.time() - t0:.0f} s", flush=True)

    model = T.Listener()
    model.load_state_dict(state)
    add("X never seen", "cnn", T.predict(model, specs, brand, xi), xi)
    add("X 5-fold", "trees", tree_probs("X", xi), xi)
    for seed in range(3):
        q = np.zeros((len(xi), 7))
        for fit_part, test_part in StratifiedKFold(5, shuffle=True, random_state=seed).split(xi, y[xi]):
            q[test_part] = T.predict(fine_tune(state, xi[fit_part], tr, data, options), specs, brand, xi[test_part])
        add(f"X 5-fold, shuffle {seed}", "cnn", q, xi)
        if seed == 0:
            keep("X", q, xi)
    res = pd.DataFrame(rows).round(4)
    res.to_csv(T.HERE / "compare.csv", index=False)
    joblib.dump(dict(table=pd.concat(pools, ignore_index=True), prior=trees["prior"]), T.CACHE / "clip_probs.joblib",
                compress=3)
    print(res[res.mic == "all"].drop_duplicates(["test", "model", "clips", "exact", "log_loss"]).to_string())
    v = res[res.test == "validation"].set_index(["brand", "mic", "model"])
    print(v[["exact", "within_one", "log_loss", "confidence_gap"]].unstack().to_string())


if __name__ == "__main__":
    main()
