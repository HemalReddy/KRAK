"""Play pretend new-brand safes with the plain CNN, the aligned one, three aligned ones averaged,
and three with the changes from change_test.py as well.

    python cnn/align_safes.py plain
    python cnn/align_safes.py aligned
    python cnn/align_safes.py average
    python cnn/align_safes.py both

Run align_test.py first, and align_average.py for "average" and "both". Uses the search settings chosen
earlier for new brands. All five picks of 60 clips are pooled. Each version replaces its lines in align_safes.csv.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

import align_test as A
import play_safes
import train as T

VERSION = sys.argv[1]
# Outside the main block on purpose: each worker process re-reads this file, and needs it too.
play_safes.simulate.HERE = A.OUT / VERSION


def answers(name):
    """Saved probabilities of this version for one hidden brand and pick."""
    if VERSION in ("average", "both"):
        recipe = "both" if VERSION == "both" else "aligned"
        return np.mean([np.load(A.OUT / f"{recipe}_{name}{A.tag(s)}.npy") for s in range(3)], 0)
    return np.load(A.OUT / f"{VERSION}_{name}.npy")


if __name__ == "__main__":
    clips, _, _, y = T.load()
    old = joblib.load(T.CACHE / "clip_probs.joblib")
    pools = [old["table"].query("pool == 'X'")]  # plain X; replaced below
    va = clips[clips.split == "validation"]
    P = play_safes.simulate.P

    def table(p, rows, pool):
        return pd.DataFrame(p, columns=P).assign(pool=pool, recording_id=rows.recording_id.values, mic=rows.mic.values,
                                                 label=rows.digits_correct.values)

    for b in "ABC":
        for pick in range(A.PICKS):
            pools.append(table(answers(f"{b}_pick{pick}"), va[va.safe_brand == b], f"new60:{b}"))
    if VERSION != "plain":
        xs, parts = clips[clips.split == "X"], []
        for k, (_, t) in enumerate(A.StratifiedKFold(5, shuffle=True, random_state=0).split(xs, xs.digits_correct)):
            parts.append(table(answers(f"X_shuffle0_{k}"), xs.iloc[t], "X"))
        pools[0] = pd.concat(parts)
    play_safes.simulate.HERE.mkdir(exist_ok=True)
    joblib.dump(dict(table=pd.concat(pools, ignore_index=True), prior=old["prior"]),
                play_safes.simulate.HERE / "clip_probs.joblib")
    with ProcessPoolExecutor(6) as ex:
        jobs = [(p, "report", "bayes", .03, "informative", 1.0, False) for p in ("new60:A", "new60:B", "new60:C", "X")]
        res = play_safes.simulate.run(ex, jobs, 500, 2)
    out = res.groupby("pool").agg(score=("score", "mean"), score_pm=("score", play_safes.simulate.interval),
                                  open_rate=("opened", "mean")).round(2).reset_index()
    out["pool"] = ["X 5-fold" if p == "X" else f"{p[-1]} after 60 clips" for p in out.pool]
    out.insert(0, "version", VERSION)
    path = T.HERE / "align_safes.csv"
    if path.exists():
        out = pd.concat([pd.read_csv(path).query("version != @VERSION"), out])
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
