"""What happened in a finished run? Only reads play_logs/, and trains or tunes nothing.

    python analyse_run.py 226      writes analysis/run226.csv and prints the rest

Once a safe is open its code is known, so the true tick count of every guess on it is known too.
"expected" is the CNN's accuracy on validation clips (hidden brands stand in for X), reweighted to
this run's mix of true counts, because low counts come up far more often in a game than in the dataset.
"""
import hashlib
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.io import wavfile

import play
import train as T
from play import ROOT, shared_digits

P = [f"p{t}" for t in range(7)]
MODEL_POOLS = {**{b: [f"both:{b}"] for b in "ABC"}, "X": [f"new60:{b}" for b in "ABC"]}


def sound(path):
    return hashlib.sha256(wavfile.read(path)[1].tobytes()).hexdigest()


def load(run):
    log = play.Log(play.ROOT / f"play_logs/run{run}.jsonl")
    d = pd.DataFrame([dict(safe=r["safe"], code=r["code"], used=r["used"], opened=r["opened"], **r["info"],
                           **dict(zip(P, r["p"]))) for r in log.rows.values()])
    d["true"] = [shared_digits(a, b) for a, b in zip(d.safe.map(d[d.opened].set_index("safe").code), d.code)]
    d["sound"] = [sound(log.clips / f"safe{s}_{c}.wav") for s, c in zip(d.safe, d.code)]
    return d


def hearing(g):
    """The usual scores, plus how often the true count got under 1% (rare if the CNN's percentages are right)."""
    p, y = g[P].values, g.true.values
    p = p / p.sum(1, keepdims=True)
    return pd.Series(dict(clips=len(g), **T.score(p, y), sure_of=p.max(1).mean(),
                          truth_under_1pct=(p[np.arange(len(y)), y] < .01).mean(),
                          forecast_under_1pct=np.where(p < .01, p, 0).sum(1).mean()))


def expected(g, brand):
    """Validation accuracy per true count, averaged with this run's counts."""
    t = joblib.load(T.CACHE / f"{'align/both' if brand == 'X' else 'both'}/clip_probs.joblib")["table"]
    t = t[t.pool.isin(MODEL_POOLS[brand])]
    right = (t[P].values.argmax(1) == t.label).groupby(t.label).mean()
    return right.reindex(g.true).mean()


def main():
    run = sys.argv[1]
    d = load(run)
    ends = d[d.opened].assign(marks=lambda s: [play.marks(True, u, 6) for u in s.used])
    safes = ends.groupby("safe_brand").agg(safes=("safe", "size"), marks=("marks", "mean"), marks_sd=("marks", "std"),
                                           guesses=("used", "mean"), worst=("used", "max"))
    safes["marks_pm"] = 1.96 * safes.pop("marks_sd") / np.sqrt(safes.safes)
    heard = d[~d.opened]
    table = safes.join(pd.DataFrame({b: hearing(g) for b, g in heard.groupby("safe_brand")}).T)
    table["expected_exact"] = [expected(heard[heard.safe_brand == b], b) for b in table.index]
    out = [table.reset_index().assign(by="brand", group="all")]
    for by in ("mic", "firmware", "room", "true"):
        scores = heard.groupby(["safe_brand", by])[[*P, "true"]].apply(hearing).reset_index()
        out.append(scores.rename(columns={by: "group"}).assign(by=by))
    out = pd.concat(out)[["by", "safe_brand", "group", *table.columns]]
    (ROOT / "analysis").mkdir(exist_ok=True)
    out.astype({c: float for c in out.columns[3:]}).round(4).to_csv(ROOT / f"analysis/run{run}.csv", index=False)
    print(out.round(3).to_string(index=False), "\n\nAll safes:", ends.marks.mean().round(2), "marks")

    clips = pd.read_csv(T.CACHE / "clips.csv")
    known = {sound(ROOT / "krak_dataset" / f / "recordings" / f"{r}.wav"): b
             for f, r, b in clips[["folder", "recording_id", "safe_brand"]].values}
    print("\nExact copies of the", len(known), "training, validation and X clips (the test clips are not checked):")
    print(d.assign(copy_of=d.sound.map(known).fillna("none")).groupby(["safe_brand", "copy_of"]).size().to_string())
    print("Different recordings per brand:\n", d.groupby("safe_brand").sound.agg(["size", "nunique"]).to_string())
    print("\nKnown true counts:\n", pd.crosstab(d.safe_brand, d.true, margins=True).to_string())


if __name__ == "__main__":
    main()
