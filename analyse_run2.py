"""Why did official run 2 (run 315, 91.56) beat run 1 (run 226, 87.41)? Reads both logs and trains nothing.

    python analyse_run2.py 3      workers; writes analysis/run2_hearing.csv and analysis/run2_marks.csv

Run 2's CNNs (weights_run1/) had learnt from run 1's recordings, and run 2 played some of those again. Only
the recordings that run 1 never had give an honest accuracy. Run 1's CNNs (weights/) also hear all of run 2
here, so both sets are judged on the same clips. Then safes are simulated with those answers, changing one
thing at a time: the CNNs, then the share of repeated recordings. What is left of the real change is luck.

Result: of the 4.15 marks gained, about 3.0 come from hearing better, nearly all on X, and about 1.1 from the
21% of clips that run 1 had too. Luck was close to nothing: 87.5 and 91.6 were expected. On new recordings X
rose from 76.0 to 82.3% exact; A, B and C gained 0.3 to 0.4 points, though their log loss clearly fell.
A on the phone stays the weakest, at 60%.
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd

import analyse_run as R
from play import FLOOR, ROOT, Ears
from search import DIGITS, MAX_GUESSES, Search, marks, shared_digits
import official as O  # play.py puts cnn/ and search/ on the path
import train as T

SAVED = T.CACHE / "run2_heard.pkl"
OLD = [f"o{t}" for t in range(7)]


def load():
    """Run 2's clips, with the answers of its own CNNs (p0-p6) and of run 1's (o0-o6)."""
    if not SAVED.exists():
        d, ears = R.load(315), Ears("weights")
        d["in_run1"] = d.sound.isin(set(R.load(226).sound))
        info = d[["safe_brand", "firmware", "mic", "room"]].to_dict("records")
        clips = [ROOT / f"play_logs/run315/safe{s}_{c}.wav" for s, c in zip(d.safe, d.code)]
        d[OLD] = [ears.hear(c.read_bytes(), i) for c, i in zip(clips, info)]
        d.to_pickle(SAVED)
    return pd.read_pickle(SAVED)


def evidence(d, columns, folder):
    prior = json.loads((ROOT / folder / "tables.json").read_text())["prior"]
    return O.evidence(d[columns].values, np.stack([prior[b] for b in d.safe_brand]))


def hearing(d, old, new):
    """Both sets of CNNs on the same clips, as the search uses their answers, with ranges from redrawing safes."""
    rows, y = [], d.true.values
    groups = {"all": pd.Series("all", d.index), "brand": d.safe_brand, "brand and mic": d.safe_brand + " " + d.mic,
              "brand and firmware": d.safe_brand + " " + d.firmware.astype(str)}
    for clips, seen in (("new", ~d.in_run1.values), ("also in run 1", d.in_run1.values)):
        for by, group in groups.items():
            for g in sorted(group.unique()):
                k = seen & (group == g).values
                for name, p in (("weights", old), ("weights_run1", new)):
                    rows.append(dict(clips=clips, by=by, group=g, models=name, n=k.sum(), **T.score(p[k], y[k]),
                                     **O.compare(old[k], p[k], y[k], d.safe.values[k])))
    return pd.DataFrame(rows)


def play(pools, brand, seed, n=20):
    """Marks in n simulated safes. Every version gets the same codes and the same draws.
    pools: {version: (table of new clips, table of repeated clips, share of repeated clips)}"""
    table = json.loads((ROOT / "weights/tables.json").read_text())["heard_as"][brand]
    rng, ready = np.random.default_rng([seed, 1]), {}
    safes = next(iter(pools.values()))[0].safe.unique()
    drawn = rng.choice(safes, len(safes))  # other safes every time, so that the range covers their luck too
    for v, (new, again, share) in pools.items():
        new = pd.concat([new[new.safe == s] for s in drawn])
        ready[v] = [[g.loc[g.true == t, range(7)].values for t in range(6)] for g in (new, again)], share
    rows = []
    for k in range(n):
        code, row = f"{np.random.default_rng([seed, k]).integers(10 ** DIGITS):06d}", dict(brand=brand, seed=seed)
        for v, (pool, share) in ready.items():
            search = Search(np.ones(7) / 7, table, FLOOR[brand])  # the prior is already divided out
            for used in range(1, MAX_GUESSES + 1):
                guess = search.next_guess()
                ticks = shared_digits(code, guess)
                if ticks == DIGITS:
                    break
                draw = np.random.default_rng([seed, k, used])
                heard = pool[int(draw.random() < share)][ticks]
                search.update(guess, heard[draw.integers(len(heard))])
            row[v] = marks(ticks == DIGITS, used, ticks)
        rows.append(row)
    return rows


def main():
    d = load()
    opened = d[~d.opened]
    old, new = evidence(opened, OLD, "weights"), evidence(opened, R.P, "weights_run1")
    res = hearing(opened, old, new).round(4)
    res.to_csv(ROOT / "analysis/run2_hearing.csv", index=False)
    print(res.to_string())
    print(d.groupby("safe_brand").agg(sent=("sound", "size"), different=("sound", "nunique"), in_run1=("in_run1", "mean")))

    def table(p, keep):
        return pd.DataFrame(p[keep]).assign(safe=opened.safe.values[keep], true=opened.true.values[keep],
                                            mic=opened.mic.values[keep])
    jobs = []
    for b in "ABCX":
        i, seen = (opened.safe_brand == b).values, opened.in_run1.values
        fresh, again, share = table(new, i & ~seen), table(new, i & seen), seen[i].mean()
        pools = {"run 1's CNNs": (table(old, i & ~seen), again, 0), "run 2's CNNs": (fresh, again, 0),
                 "and repeats": (fresh, again, share), "no phone": (fresh[fresh.mic != "phone"], again, 0)}
        jobs += [joblib.delayed(play)(pools, b, s) for s in range(24)]
    m = pd.DataFrame(sum(joblib.Parallel(int(sys.argv[1]))(jobs), []))
    versions = m.columns[2:]
    m = m.groupby(["brand", "seed"])[list(versions)].mean()
    share = pd.Series(dict(A=34, B=33, C=33, X=100)) / 200
    m = pd.concat([m, pd.concat({"all": m.mul(share, level="brand", axis=0).groupby("seed").sum()})])
    out = []
    for before, after in zip([None, *versions[:2], versions[1]], versions):
        gain = m[after] - (m[before] if before else m[after])
        g = gain.groupby(level=0)
        out.append(pd.DataFrame(dict(version=after, compared_with=before, marks=m[after].groupby(level=0).mean(),
                                     gain=g.mean(), low=g.quantile(.025), high=g.quantile(.975))))
    out = pd.concat(out).round(2)
    out.to_csv(ROOT / "analysis/run2_marks.csv", index_label="brand")
    print(out.to_string())


if __name__ == "__main__":
    main()
