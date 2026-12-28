"""Do four CNNs averaged play A, B and C safes better than one?

    python cnn/average_test.py       needs the models from slide_test.py and tune_x.py

  single    the CNN play.py used until now (x60.pt)
  average   mean answer of the four seeds of the kept recipe

Averaging can make a model too unsure. The power printed first says how much sharper its answers
should be; it came out near 1 (no correction), so none is used. It is fitted on half of the
validation clips, and all scores come from the other half.
Writes average.csv.
"""
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar

import play_safes
import train as T

S = play_safes.simulate
# Outside the main block on purpose: each worker process re-reads this file, and needs it too.
S.HERE = T.CACHE / "average"
SAFES, VERSIONS = 1000, ("single", "average")


def sharpen(p, power):
    q = p ** power
    return q / q.sum(1, keepdims=True)


def main():
    torch.set_num_threads(8)
    clips, specs, brand, y = T.load()
    va = np.flatnonzero(clips.split == "validation")
    model = T.Listener()
    model.load_state_dict(torch.load(T.CACHE / "x60.pt"))
    p = dict(single=T.predict(model, specs, brand, va),
             average=np.mean([np.load(T.CACHE / f"slide/still_{s}.npy") for s in range(4)], 0))
    ids, B, y = clips.recording_id.values[va], clips.safe_brand.values[va], y[va]

    # The simulator's own split into tuning and reporting clips.
    rng = np.random.default_rng(5)
    half = {r: rng.random() < .5 for r in np.unique(ids)}
    tune = np.array([half[r] for r in ids])
    loss = lambda t: T.score(sharpen(p["average"][tune], t), y[tune])["log_loss"]  # noqa: E731
    power = minimize_scalar(loss, bounds=(.5, 2), method="bounded").x
    print(f"power {power:.3f}")

    S.HERE.mkdir(exist_ok=True)
    table = pd.concat([pd.DataFrame(p[v], columns=S.P).assign(pool=[f"{v}:{b}" for b in B], recording_id=ids, mic=clips.mic.values[va], label=y)
                       for v in VERSIONS], ignore_index=True)
    joblib.dump(dict(table=table, prior=joblib.load(T.CACHE / "clip_probs.joblib")["prior"]), S.HERE / "clip_probs.joblib")
    with ProcessPoolExecutor(5) as ex:
        res = S.run(ex, [(f"{v}:{b}", "report", "bayes", .01, "informative", 1.0, False) for v in VERSIONS for b in "ABC"], SAFES, 4)
    res[["version", "brand"]] = res.pool.str.split(":", expand=True).values
    rows = []
    for v in VERSIONS:
        for b in ("all", *"ABC"):
            g, c = res[(res.version == v) & ((res.brand == b) | (b == "all"))], ~tune & ((B == b) | (b == "all"))
            rows.append(dict(version=v, brand=b, marks=g.score.mean(), marks_pm=S.interval(g.score), opened=g.opened.mean(), **T.score(p[v][c], y[c])))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(T.HERE / "average.csv", index=False)
    print(out.to_string())
    # Every version faces the same secret codes, so compare safe by safe.
    marks = {v: res[res.version == v].reset_index().score for v in VERSIONS}
    d = marks["average"] - marks["single"]
    print(f"average minus single: {d.mean():+.2f} marks, plus or minus {S.interval(d):.2f}")


if __name__ == "__main__":
    main()
