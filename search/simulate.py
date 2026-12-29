"""Play pretend safes with real clips, to see how the search would score.

    python search/simulate.py        writes search/sim_results.csv

For each guess we work out the true tick count, then draw a real clip with that label and
give the search the model's probabilities for it (never a clip that model trained on).
Two things to keep in mind:
  * Some labels are wrong, so some clips hold a different count than we pretend. That makes
    the simulator pessimistic.
  * Clips are reused, above all the 60 X clips. Real clips will vary more, and errors here
    can repeat, so results can be too rosy or too gloomy, and the error bars too small.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from search import DIGITS, MAX_GUESSES, Elimination, Search, marks, shared_digits  # noqa: E402

FLOORS = [.003, .01, .03, .06, .1, .2]
STYLES = [("likeliest", 0), ("informative", 1.0), ("informative", 3.0)]
P = [f"p{t}" for t in range(7)]
_data = {}


def load():
    """Clips by pool, half and label. Tuning and reporting use different clips as well as different safes."""
    if _data:
        return _data
    d = joblib.load(HERE / "clip_probs.joblib")
    t = d["table"]
    rng, half = np.random.default_rng(5), {}
    for rid in np.unique(t.recording_id):
        half[rid] = "tune" if rng.random() < .5 else "report"
    t["half"] = t.recording_id.map(half)
    for pool, g in t.groupby("pool"):
        for part in ("tune", "report"):
            q = g if pool == "X" else g[g.half == part]  # only 60 X clips: use them all, never for tuning
            _data[pool, part] = [(z[P].values, z.mic.values) for _, z in ((k, q[q.label == k]) for k in range(7))]
        source = t[t.pool.str.startswith("new60:")] if pool == "X" else g
        c = source[source.half == "tune"]
        # How often each count is heard as each other count, plus 1 so nothing is "impossible".
        m = np.ones((7, 7))
        np.add.at(m, (c.label.values, c[P].values.argmax(1)), 1)
        _data[pool, "channel"] = m
    _data["prior"] = d["prior"]
    return _data


def play(job):
    """One batch of safes. Returns one row per safe."""
    pool, part, method, floor, style, bonus, one_mic, seed, n = job
    d, rows = load(), []
    clips, prior = d[pool, part], d["prior"][pool[-1]]
    for k in range(n):
        rng = np.random.default_rng([seed, k])  # same seed, same secret codes for every method
        code = f"{rng.integers(10 ** DIGITS):06d}"
        mic = rng.choice(["lab_condenser", "contact_piezo", "phone"])
        s = Search(prior, d[pool, "channel"], floor, style, bonus) if method == "bayes" else Elimination(rng)
        spent = 0.0
        for used in range(1, MAX_GUESSES + 1):
            t0 = time.perf_counter()
            g = s.next_guess()
            spent += time.perf_counter() - t0
            ticks = shared_digits(code, g)
            if ticks == DIGITS:
                break
            if method == "perfect":
                p = np.eye(7)[ticks]
            else:
                probs, mics = clips[ticks]
                choice = np.flatnonzero(mics == mic) if one_mic else np.arange(len(probs))
                p = probs[rng.choice(choice)]
            t0 = time.perf_counter()
            s.update(g, p)
            spent += time.perf_counter() - t0
        opened = ticks == DIGITS
        rows.append(dict(pool=pool, part=part, method=method, floor=floor, style=style, bonus=bonus, one_mic=one_mic,
                         opened=opened, guesses=used, score=marks(opened, used, ticks), ms=1000 * spent / used))
    return rows


def run(ex, settings, safes, seed, batch=20):
    jobs = [(*s, seed * 1000 + i, batch) for s in settings for i in range(safes // batch)]
    return pd.DataFrame([r for rows in ex.map(play, jobs) for r in rows])


def interval(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main():
    pools = ["A", "B", "C"]
    new = [f"{k}:{b}" for k in ("new", "new60") for b in "ABC"]
    with ProcessPoolExecutor(max(1, min(12, (os.cpu_count() or 2) - 4))) as ex:
        t0 = time.time()
        tune = run(ex, [(p, "tune", "bayes", f, s, b, False) for p in pools + new[3:] for f in FLOORS for s, b in STYLES],
                   60, 1)
        # One setting for known brands and one for new brands; both picked on tuning clips only.
        tune["kind"] = np.where(tune.pool.str.startswith("new"), "new brand", "known brand")
        t = tune.groupby(["kind", "style", "bonus", "floor"]).score.mean().unstack()
        print("== Tuning: mean score by floor\n", t.round(1).to_string())
        best = {k: tune[tune.kind == k].groupby(["floor", "style", "bonus"]).score.mean().idxmax()
                for k in ("known brand", "new brand")}
        print("chosen", best, f"{time.time() - t0:.0f}s")
        settings = []
        for p in pools + new + ["X"]:
            s = best["known brand" if p in pools else "new brand"]
            settings += [(p, "report", "bayes", *s, False), (p, "report", "hard", 0, "", 0, False)]
            if p != "X":
                settings.append((p, "report", "bayes", *s, True))
        res = pd.concat([run(ex, settings, 500, 2), run(ex, [("A", "report", "perfect", 0, "", 0, False)], 3000, 3)])
        print(f"{time.time() - t0:.0f}s")
    out = []
    for (pool, method, one), g in res.groupby(["pool", "method", "one_mic"]):
        out.append(dict(pool=pool, method=method, one_mic_per_safe=one, safes=len(g), score=g.score.mean(),
                        score_pm=interval(g.score),
                        open_rate=g.opened.mean(), open_pm=interval(g.opened.astype(float)), guesses_all=g.guesses.mean(),
                        guesses_if_opened=g[g.opened].guesses.mean(), ms_per_guess=g.ms.mean(), ms_worst_safe=g.ms.max()))
    out = pd.DataFrame(out)
    # Official-like mix: half X, half an even blend of A, B and C.
    known = out[out.pool.isin(pools)]
    for method in ("bayes", "hard"):
        k = known[(known.method == method) & ~known.one_mic_per_safe]
        for name, x in (("X clips", out[out.pool == "X"]), ("new60 stand-ins", out[out.pool.str.startswith("new60")]),
                        ("new stand-ins", out[out.pool.str.startswith("new:")])):
            x = x[(x.method == method) & ~x.one_mic_per_safe]
            pm = lambda c: .5 * np.hypot(np.sqrt((k[c] ** 2).sum()) / 3, np.sqrt((x[c] ** 2).sum()) / len(x))  # noqa: E731
            out.loc[len(out)] = dict(pool=f"MIX 50% ABC + 50% {name}", method=method, one_mic_per_safe=False,
                                     safes=k.safes.sum() + x.safes.sum(),
                                     score=(k.score.mean() + x.score.mean()) / 2, score_pm=pm("score_pm"),
                                     open_rate=(k.open_rate.mean() + x.open_rate.mean()) / 2, open_pm=pm("open_pm"),
                                     guesses_all=(k.guesses_all.mean() + x.guesses_all.mean()) / 2, guesses_if_opened=np.nan,
                                     ms_per_guess=max(k.ms_per_guess.max(), x.ms_per_guess.max()),
                                     ms_worst_safe=max(k.ms_worst_safe.max(), x.ms_worst_safe.max()))
    out.round(3).to_csv(HERE / "sim_results.csv", index=False)
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
