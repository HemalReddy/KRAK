"""EXPERIMENT: the CNNs of official run 2 (weights_run1/), trained again with the recordings of run 2 added.

    python cnn/official2.py data       adds run 2's new recordings to those in official.py's table
    python cnn/official2.py test 4 4   train without the held-out safes and judge; workers, threads each
    python cnn/official2.py final 4 4  train on everything, for play.py --models weights_run2

Only the extra recordings are new: the recipes, seeds and other clips are those of weights_run1/ ("joint" for
X, "abc" for A, B and C, see official.py). A fifth of run 2's safes per brand is held out, chosen before any
training, and no recording played in them is trained on, not even one that run 1 had too. weights_run1/ did
learn from those, so the fair comparison is on the recordings that only run 2 had.

Result: a tie on the 1,027 recordings neither had learnt: 81.3% exact before, 81.0% after; log loss .516 and
.510 (change -.015 to +.002). On the 264 that weights_run1/ had learnt, it was right on 89.0% and the new CNNs,
which had not, on 79.6%. So what run 2 adds is mostly knowing recordings that come up again.

Needs official.py data first, and the clips and true counts of both runs in clips/ (see official.py).
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd

import official as O
import train as T

ROOT, OUT = O.ROOT, T.CACHE / "official2"


def make_data():
    """official.py's rows, then the recordings that only run 2 had. held: the held-out safe that played it."""
    old, pictures, _, _ = O.load()
    d1, d = O.recordings(226), O.recordings(315)
    held = d[d.safe.isin(O.held_out(d))].drop_duplicates("sound").set_index("sound").safe
    run1 = old.split.str.startswith("official")
    old["held"] = old.recording_id.where(run1).map(d1.set_index("recording_id").sound).map(held)
    d = d[~d.sound.isin(d1.sound)].drop_duplicates("sound")
    d = d.assign(recording_id="run2_" + d.recording_id, split="run 2", held=d.sound.map(held))
    both = pd.concat([old, d], ignore_index=True)[old.columns]
    O.write_data(both, pictures, d.file.tolist(), OUT)
    print(both.assign(held=both.held.notna()).groupby(["split", "held", "safe_brand"]).size().unstack())


def rows_for(version, clips, final):
    """The rows weights_run1/ learnt from, plus run 2's. X learns together with the dataset's training clips."""
    split, x = clips.split, clips.safe_brand == "X"
    extra = split.str.startswith("official") | split.isin(["run 2", "run 3"])  # official3.py adds run 3
    use = (split == "train") | (extra | (split == "X")) & x if version == "joint" else \
        split.isin(["train", "validation"]) | extra & ~x
    return np.flatnonzero(use if final else use & clips.held.isna())


def fit(version, seed, threads, final):
    out = OUT / ("final" if final else "test") / f"{version}_{seed}.pt"
    if not out.exists():
        data = O.load(OUT)
        O.train(version, seed, threads, data, rows_for(version, data[0], final), out)


def priors(clips, y, final):
    abc, x = rows_for("abc", clips, final), rows_for("joint", clips, final)
    B = clips.safe_brand.values
    return {b: O.counts(y[abc][B[abc] == b]).tolist() for b in "ABC"} | {"X": O.counts(y[x][B[x] == "X"]).tolist()}


def judge():
    clips, specs, facts, y = O.load(OUT)
    B, before = clips.safe_brand.values, ROOT / "weights_run1"
    shift = O.x_shift(clips, specs, np.flatnonzero(clips.split == "train"))
    prior = {"weights_run1": json.loads((before / "tables.json").read_text())["prior"],
             "with run 2": priors(clips, y, False)}
    ready = (clips.held.notna() & (clips.digits_correct < 6)).values
    rows, kept = [], []
    for name, those in (("only in run 2", clips.split == "run 2"), ("also in run 1", clips.split != "run 2")):
        i, said = np.flatnonzero(ready & those), {}
        for v in prior:
            p = np.zeros((len(i), 7))
            for x, kind, file in ((True, "joint", "x"), (False, "abc", "abc")):
                k = (B[i] == "X") == x
                paths = [before / f"{file}_{s}.pt" if v == "weights_run1" else OUT / f"test/{kind}_{s}.pt"
                         for s in range(O.SEEDS[kind])]
                p[k] = O.answers(paths, specs, facts, i[k], shift if x else None)
            said[v] = O.evidence(p, np.stack([prior[v][b] for b in B[i]]))
            kept.append(pd.DataFrame(said[v]).assign(models=v, clips=name, brand=B[i], safe=clips.held.values[i],
                                                     true=y[i]))
        t = clips.iloc[i]
        groups = {"all": pd.Series("all", t.index), "brand": t.safe_brand,
                  "A, B and C": pd.Series(np.where(t.safe_brand == "X", "X", "A, B and C"), t.index),
                  "brand and mic": t.safe_brand + " " + t.mic}
        for by, group in groups.items():
            for g in sorted(group.unique()):
                k = (group == g).values
                rows += [dict(clips=name, by=by, group=g, models=v, n=k.sum(), **T.score(p[k], y[i][k]),
                              **O.compare(said["weights_run1"][k], p[k], y[i][k], t.held.values[k]))
                         for v, p in said.items()]
    res = pd.DataFrame(rows).round(4)
    res.to_csv(T.HERE / "official2.csv", index=False)
    pd.concat(kept).to_pickle(OUT / "answers.pkl")
    print(res.to_string())


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "data":
        make_data()
    else:
        (OUT / kind).mkdir(exist_ok=True)
        jobs = [(v, s) for v in ("joint", "abc") for s in range(O.SEEDS[v])]
        joblib.Parallel(int(sys.argv[2]))(joblib.delayed(fit)(*j, int(sys.argv[3]), kind == "final") for j in jobs)
        if kind == "test":
            judge()
        else:
            clips, _, _, y = O.load(OUT)
            O.save_final("weights_run2", OUT / "final", priors(clips, y, True))
