"""Play pretend new-brand safes with the plain and the aligned CNN (run align_test.py first).

    python cnn/align_safes.py plain
    python cnn/align_safes.py aligned

Uses the search settings chosen yesterday for new brands. All five picks of 60 clips are pooled.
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

if __name__ == "__main__":
    clips, _, _, y = T.load()
    old = joblib.load(T.CACHE / "clip_probs.joblib")
    pools = [old["table"].query("pool == 'X'")]  # plain X; replaced below for aligned
    va = clips[clips.split == "validation"]
    P = play_safes.simulate.P

    def table(p, rows, pool):
        return pd.DataFrame(p, columns=P).assign(pool=pool, recording_id=rows.recording_id.values, mic=rows.mic.values, label=rows.digits_correct.values)

    for b in "ABC":
        for pick in range(A.PICKS):
            pools.append(table(np.load(A.OUT / f"{VERSION}_{b}_pick{pick}.npy"), va[va.safe_brand == b], f"new60:{b}"))
    if VERSION == "aligned":
        xs, parts = clips[clips.split == "X"], []
        for k, (_, t) in enumerate(A.StratifiedKFold(5, shuffle=True, random_state=0).split(xs, xs.digits_correct)):
            parts.append(table(np.load(A.OUT / f"aligned_X_shuffle0_{k}.npy"), xs.iloc[t], "X"))
        pools[0] = pd.concat(parts)
    play_safes.simulate.HERE.mkdir(exist_ok=True)
    joblib.dump(dict(table=pd.concat(pools, ignore_index=True), prior=old["prior"]), play_safes.simulate.HERE / "clip_probs.joblib")
    with ProcessPoolExecutor(8) as ex:
        jobs = [(p, "report", "bayes", .03, "informative", 1.0, False) for p in ("new60:A", "new60:B", "new60:C", "X")]
        res = play_safes.simulate.run(ex, jobs, 500, 2)
    print(VERSION, res.groupby("pool").agg(score=("score", "mean"), pm=("score", play_safes.simulate.interval), opened=("opened", "mean")).round(2).to_string())
