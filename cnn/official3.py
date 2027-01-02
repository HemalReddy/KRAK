"""The recordings of official run 3 that runs 1 and 2 never had: an honest test for new ideas.

    python cnn/official3.py data            adds them to official2.py's table -> cnn/.cache/official3/
    python cnn/official3.py count 2 8 1     train that idea; workers, threads each, seeds. Then judge it

weights_run2/ played run 3 but has not learnt from these. The safes are split once, per brand: "choose" picks
between ideas, "final" is for one last check. A recording played in both halves counts as "final" only.

Result of count (official3_count.csv, one seed, trained on the same clips): clearly worse, so it was stopped there.
82.3 -> 77.9% exact on the choosing half, log loss 0.501 -> 0.558. Averaged with today's CNN it was a tie.

Needs official2.py data first, and run 3's clips and true counts in clips/ (run_info.py 622).
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch

import official as O
import official2 as O2
import train as T

OUT = T.CACHE / "official3"
IDEAS = {"count": T.Counter}


def make_data():
    """official2.py's rows, then run 3's new recordings. half: which half of the safes played it."""
    old, pictures, _, _ = O.load(T.CACHE / "official2")
    d, rng = O.recordings(622), np.random.default_rng(3)
    safes = d.drop_duplicates("safe")
    final = np.concatenate([rng.permutation(g.safe)[:len(g) // 2] for _, g in safes.groupby("safe_brand")])
    d["half"] = np.where(d.safe.isin(final), "final", "choose")
    d = d[~d.sound.isin([*O.recordings(226).sound, *O.recordings(315).sound])]
    d = d.sort_values("half", ascending=False, kind="stable").drop_duplicates("sound")  # "final" comes first
    d = d.assign(recording_id="run3_" + d.recording_id, split="run 3")
    both = pd.concat([old, d], ignore_index=True)[[*old.columns, "half"]]
    O.write_data(both, pictures, d.file.tolist(), OUT)
    print(both.groupby(["split", "half", "safe_brand"]).size().unstack())


def fit(idea, version, seed, threads):
    """Trained like weights_run2/, on the same clips."""
    out = OUT / f"{idea}_{version}_{seed}.pt"
    if not out.exists():
        data = O.load(OUT)
        O.train(version, seed, threads, data, O2.rows_for(version, data[0], True), out, IDEAS[idea])


def judge(idea, seeds, half="choose"):
    """Each seed against the same seed of weights_run2/, then their averages, on one half of run 3's safes."""
    clips, specs, facts, y = O.load(OUT)
    i, B, before = np.flatnonzero((clips.half == half) & (y < 6)), clips.safe_brand.values, O.ROOT / "weights_run2"
    shift = O.x_shift(clips, specs, np.flatnonzero(clips.split == "train"))
    tables = json.loads((before / "tables.json").read_text())
    prior = np.stack([tables["prior"][b] for b in B[i]])

    def hear(path, network, which):
        p = np.zeros((len(i), 7))
        for x, version in ((True, "joint"), (False, "abc")):
            k = (B[i] == "X") == x
            p[k] = O.answers([path(version, s) for s in which], specs, facts, i[k], shift if x else None, network)
        return O.evidence(p, prior)

    rows, t = [], clips.iloc[i]
    groups = {"all": pd.Series("all", t.index), "brand": t.safe_brand, "phone, by brand": t.safe_brand.where(t.mic == "phone")}
    for which in [[s] for s in range(seeds)] + [list(range(seeds))] * (seeds > 1):
        old = hear(lambda v, s: before / f"{'x' if v == 'joint' else v}_{s}.pt", T.Listener, which)
        new = hear(lambda v, s: OUT / f"{idea}_{v}_{s}.pt", IDEAS[idea], which)
        for name, p in {"weights_run2": old, idea: new, "both averaged": (old + new) / 2}.items():
            for by, group in groups.items():
                for g in sorted(group.dropna().unique()):
                    k = (group == g).values
                    rows.append(dict(half=half, seeds=str(which), by=by, group=g, models=name, n=k.sum(),
                                     **T.score(p[k], y[i][k]), **O.compare(old[k], p[k], y[i][k], t.safe.values[k])))
    res = pd.DataFrame(rows).round(4)
    print(res.to_string())
    return res


if __name__ == "__main__":
    if sys.argv[1] == "data":
        make_data()
    else:
        idea, (workers, threads, seeds) = sys.argv[1], map(int, sys.argv[2:5])
        jobs = [(v, s) for s in range(seeds) for v in ("joint", "abc")]
        joblib.Parallel(workers)(joblib.delayed(fit)(idea, *j, threads) for j in jobs)
        torch.set_num_threads(8)
        judge(idea, seeds).to_csv(T.HERE / f"official3_{idea}.csv", index=False)
