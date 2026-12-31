"""Do four CNNs with the changes from change_test.py play A, B and C safes better than the four before?

    python cnn/average_test.py       needs the models from slide_test.py and change_test.py

  current   average of the four CNNs play.py used before these
  both      average of four trained on more varied clips and told the firmware
  sharp     the same, but surer of itself: averaging makes the answers too unsure

How much sharper is fitted on half of the validation clips, and all scores come from the other half.
Writes average.csv, and .cache/both/ for the simulator and analyse_run.py.
"""
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import play_safes
import train as T

S = play_safes.simulate
# Outside the main block on purpose: each worker process re-reads this file, and needs it too.
S.HERE = T.CACHE / "both"
SAFES, VERSIONS = 1000, ("current", "both", "sharp")


def sharpen(p, power):
    q = p ** power
    return q / q.sum(1, keepdims=True)


def main():
    clips = pd.read_csv(T.CACHE / "clips.csv").query("split == 'validation'")
    p = dict(current=np.mean([np.load(T.CACHE / f"slide/still_{s}.npy") for s in range(4)], 0),
             both=np.mean([np.load(T.CACHE / f"change/both_{s}.npy") for s in range(4)], 0))
    ids, B, y = clips.recording_id.values, clips.safe_brand.values, clips.digits_correct.values

    # The simulator's own split into tuning and reporting clips.
    rng = np.random.default_rng(5)
    half = {r: rng.random() < .5 for r in np.unique(ids)}
    tune = np.array([half[r] for r in ids])
    loss = lambda t: T.score(sharpen(p["both"][tune], t), y[tune])["log_loss"]  # noqa: E731
    power = minimize_scalar(loss, bounds=(.5, 2), method="bounded").x
    p["sharp"] = sharpen(p["both"], power)
    print(f"power {power:.3f}")

    S.HERE.mkdir(exist_ok=True)
    table = pd.concat([pd.DataFrame(p[v], columns=S.P).assign(pool=[f"{v}:{b}" for b in B], recording_id=ids,
                                                              mic=clips.mic.values, label=y)
                       for v in VERSIONS], ignore_index=True)
    joblib.dump(dict(table=table, prior=joblib.load(T.CACHE / "clip_probs.joblib")["prior"], power=power),
                S.HERE / "clip_probs.joblib")
    with ProcessPoolExecutor(5) as ex:
        res = S.run(ex, [(f"{v}:{b}", "report", "bayes", .01, "informative", 1.0, False) for v in VERSIONS for b in "ABC"],
                    SAFES, 4)
    res[["version", "brand"]] = res.pool.str.split(":", expand=True).values
    rows = []
    for v in VERSIONS:
        for b in ("all", *"ABC"):
            g, c = res[(res.version == v) & ((res.brand == b) | (b == "all"))], ~tune & ((B == b) | (b == "all"))
            rows.append(dict(version=v, brand=b, marks=g.score.mean(), marks_pm=S.interval(g.score), opened=g.opened.mean(),
                             **T.score(p[v][c], y[c])))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(T.HERE / "average.csv", index=False)
    print(out.to_string())
    # Every version faces the same secret codes, so compare safe by safe.
    marks = {v: res[res.version == v].reset_index().score for v in VERSIONS}
    for v in VERSIONS[1:]:
        d = marks[v] - marks["current"]
        print(f"{v} minus current: {d.mean():+.2f} marks, plus or minus {S.interval(d):.2f}")


if __name__ == "__main__":
    main()
