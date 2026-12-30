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
"""
import json
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile

import align_test as A
import change_test as C
import data as D
import official as O
import train as T

ROOT, OUT = O.ROOT, T.CACHE / "official2"
VERSIONS = {"joint": 3, "abc": 4}  # and how many of each


def make_data():
    """official.py's rows, then the recordings that only run 2 had. held: the held-out safe that played it."""
    sys.path.insert(0, str(ROOT))
    import analyse_run
    old, pictures, _, _ = O.load()
    d1, d = analyse_run.load(226), analyse_run.load(315)
    d = d[d.safe.isin(d[d.opened].safe)]
    rng, safes = np.random.default_rng(0), d.drop_duplicates("safe")
    held = np.concatenate([rng.permutation(g.safe)[:round(len(g) / 5)] for _, g in safes.groupby("safe_brand")])
    held = d[d.safe.isin(held)].drop_duplicates("sound").set_index("sound").safe
    sounds = pd.Series(d1.sound.values, "safe" + d1.safe.astype(str) + "_" + d1.code)
    run1 = old.split.str.startswith("official")
    old["held"] = old.recording_id.where(run1).map(sounds).map(held)
    d = d[~d.sound.isin(d1.sound)].drop_duplicates("sound").rename(columns={"true": "digits_correct"})
    files = [f"safe{s}_{c}" for s, c in zip(d.safe, d.code)]
    d = d.assign(recording_id=["run2_" + f for f in files], split="run 2", held=d.sound.map(held))
    both = pd.concat([old, d], ignore_index=True)[old.columns]
    both["firmware"] = both.firmware.astype(float)
    OUT.mkdir(exist_ok=True)
    specs = np.lib.format.open_memmap(OUT / "specs.npy", "w+", np.uint8, (len(both), *pictures.shape[1:]))
    bank = D.filters()
    specs[:len(old)] = pictures
    for i in range(0, len(d), 200):
        waves = [wavfile.read(ROOT / f"play_logs/run315/{f}.wav")[1] / 32768 for f in files[i:i + 200]]
        k = len(old) + i
        specs[k:k + len(waves)] = D.to_bytes(D.pictures(torch.tensor(np.stack(waves), dtype=torch.float32), bank))
    specs.flush()
    both.to_csv(OUT / "clips.csv", index=False)
    print(both.assign(held=both.held.notna()).groupby(["split", "held", "safe_brand"]).size().unstack())


def load():
    clips, specs = pd.read_csv(OUT / "clips.csv"), np.load(OUT / "specs.npy", mmap_mode="r")
    facts = np.stack([clips.safe_brand == b for b in "ABC"] + [clips.firmware == f for f in (1.4, 2.0)], 1)
    return clips, specs, facts.astype("float32"), clips.digits_correct.values


def rows_for(version, clips, final):
    """The rows weights_run1/ learnt from, plus run 2's. X learns together with the dataset's training clips."""
    split, x = clips.split, clips.safe_brand == "X"
    extra = split.str.startswith("official") | (split == "run 2")
    use = (split == "train") | (extra | (split == "X")) & x if version == "joint" else \
        split.isin(["train", "validation"]) | extra & ~x
    return np.flatnonzero(use if final else use & clips.held.isna())


def fit(version, seed, threads, final):
    out = OUT / ("final" if final else "test") / f"{version}_{seed}.pt"
    if out.exists():
        return
    torch.set_num_threads(threads)
    clips, specs, facts, y = load()
    known, rows = np.flatnonzero(clips.split == "train"), rows_for(version, clips, final)
    options = dict(A.OPTIONS, tails=C.tails(clips, specs, known), seed=seed, checkpoint=out.with_suffix(".resume"))
    if version == "joint":
        options["shift"] = O.x_shift(clips, specs, known)
        options["weight"] = 1 / clips.safe_brand[rows].map(clips.safe_brand[rows].value_counts()).values
    torch.manual_seed(seed)
    model = T.fit(T.Listener(4 if version == "joint" else 2, 5), specs, facts, y, rows, A.EPOCHS, A.RATE, **options)
    torch.save(model.state_dict(), out)
    out.with_suffix(".resume").unlink()
    print("trained", version, seed, flush=True)


def priors(clips, y, final):
    abc, x = rows_for("abc", clips, final), rows_for("joint", clips, final)
    B = clips.safe_brand.values
    return {b: O.counts(y[abc][B[abc] == b]).tolist() for b in "ABC"} | {"X": O.counts(y[x][B[x] == "X"]).tolist()}


def judge():
    clips, specs, facts, y = load()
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
                         for s in range(VERSIONS[kind])]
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


def save_final():
    folder, tables = ROOT / "weights_run2", json.loads((ROOT / "weights_run1/tables.json").read_text())
    clips, _, _, y = load()
    tables["prior"] = priors(clips, y, True)
    folder.mkdir(exist_ok=True)
    (folder / "tables.json").write_text(json.dumps(tables, indent=1))
    for version, name in (("joint", "x"), ("abc", "abc")):
        for s in range(VERSIONS[version]):
            shutil.copy(OUT / f"final/{version}_{s}.pt", folder / f"{name}_{s}.pt")


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "data":
        make_data()
    else:
        (OUT / kind).mkdir(exist_ok=True)
        jobs = [(v, s) for v, n in VERSIONS.items() for s in range(n)]
        joblib.Parallel(int(sys.argv[2]))(joblib.delayed(fit)(*j, int(sys.argv[3]), kind == "final") for j in jobs)
        save_final() if kind == "final" else judge()
