"""Do the wrong labels follow a pattern that the Noise lists do not use yet?

    python noise/patterns.py       writes noise/patterns.txt

Patterns are looked for on a random half of the clips and checked on the other half. Hard groups
disagree with the CNN more anyway, so the trainee is compared with the two technicians, whose clips
have the same mix of brands, mics and rooms: a real habit of the trainee shows in the trainee only.
"""
from contextlib import redirect_stdout
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta, chi2, norm

import forecast as N
from forecast import rate
from pick_v4 import compare

TOP = 10


def load(also=()):
    """One row per clip: its facts, and how well "right" and "one off" explain the label."""
    d = N.load()
    L, y = d.L, d.y
    group = L[["safe_brand", "mic", *also]].astype(str).agg(" ".join, axis=1).values
    p = N.calibrate(N.cnn(d, [0, 1])[0], y, group)
    q = N.power(p, N.fit_rates(p, y, d.who)[1])
    i = np.arange(len(L))
    L["right"], L["slip"] = q[i, y], (q @ N.SLIP)[i, y]
    pad = np.pad(q, ((0, 0), (1, 1)))
    L["up"], L["down"] = pad[i, y], pad[i, y + 2]  # the truth is one below, or one above, the label
    L["heard"], L["sure"], L["off"] = q.argmax(1), q.max(1), y - q.argmax(1)
    L["trainee"] = d.trainee

    f = joblib.load(N.ROOT / "baseline/features_cache.joblib")
    m = f["mic"].set_index(f["labels"].recording_id).loc[L.index]
    times, jumps = (m[[f"c{n}_{what}" for n in range(1, 13)]] for what in ("time", "jump"))
    L["clicks"] = m.clicks_8.astype(int)
    L["extra"] = L.clicks - L.heard  # clicks that the CNN did not count
    for name, v in dict(first=times.min(1), last=times.max(1), closest=times.diff(axis=1).min(1),
                        faintest=jumps.min(1)).items():
        L[name] = pd.qcut(v, 3, labels=["low", "mid", "high"]).astype(str)
    return L, q


def fit(g, r):
    """Log likelihood of a group's labels at this slip rate."""
    return np.log((1 - r) * g.right.values + r * g.slip.values).sum()


def uneven(g, by):
    """Do the slip rates differ between the levels? Likelihood ratio test."""
    parts = [x for _, x in g.groupby(by) if len(x) >= 20]
    whole = rate(pd.concat(parts))
    return chi2.sf(2 * sum(fit(x, rate(x)) - fit(x, whole) for x in parts), len(parts) - 1)


def excess(a, rest):
    """Rate in a cell, rate outside it, and the signed z of the difference."""
    ra, rr, both = rate(a), rate(rest), rate(pd.concat([a, rest]))
    gain = fit(a, ra) + fit(rest, rr) - fit(a, both) - fit(rest, both)
    return ra, rr, np.sign(ra - rr) * np.sqrt(max(2 * gain, 0))


def power(L, q, half, times, tries=200):
    """How often a true pattern would show in both halves: here, one room with more slips than the others."""
    g = L.trainee.values
    q, room, half, rng = q[g], L.room.values[g], half[g], np.random.default_rng(0)
    r = np.where(room == "warehouse", times, 1.)
    r *= .05 / r.mean()
    found = 0
    for _ in range(tries):
        mix = (1 - r)[:, None] * q + r[:, None] * (q @ N.SLIP)
        y = np.minimum((rng.random(len(q))[:, None] > mix.cumsum(1)).sum(1), 6)
        i = np.arange(len(y))
        t = pd.DataFrame(dict(room=room, right=q[i, y], slip=(q @ N.SLIP)[i, y]))
        found += uneven(t[half], "room") < .05 and uneven(t[~half], "room") < .05
    return found / tries


def main():
    L, q = load()
    half = np.random.default_rng(5).random(len(L)) < .5
    A, B = L[half], L[~half]
    print("Slip rates, first and second half:",
          {t: (round(rate(A[A.technician == t]), 3), round(rate(B[B.technician == t]), 3))
           for t in sorted(L.technician.unique())})

    facts = ["safe_brand", "mic", "room", "firmware"]
    sound = ["heard", "clicks", "extra", "first", "last", "closest", "faintest"]
    print("\n1. Does the slip rate differ within a fact? p-values: trainee and technicians, first half, then second")
    for by in facts + sound:
        print(f"  {by:15s}", *(f"{uneven(H[H.trainee == who], by):.4f}" for H in (A, B) for who in (True, False)))

    for name, H in (("as above", L), ("CNN confidence corrected per firmware", load(["firmware"])[0])):
        print(f"  Firmware, {name}:", {(t, f): round(rate(x), 3) for (t, f), x in H.groupby(["technician", "firmware"])},
              "p", *(f"{uneven(H[h & (H.trainee == who)], 'firmware'):.3f}" for h in (half, ~half) for who in (True, False)))
    for times in (2, 3):
        print(f"  A room with {times}x the trainee's slip rate would show in both halves {power(L, q, half, times):.0%} of the time")

    rows = []
    for n in (1, 2, 3):
        for by in map(list, combinations(facts + sound, n)):
            if n == 3 and not set(by) <= set(facts):
                continue
            for who in (True, False):
                g = A[A.trainee == who]
                for cell, a in g.groupby(by):
                    if len(a) >= 60:
                        rows.append((who, by, cell, len(a), *excess(a, g.drop(a.index))))
    R = pd.DataFrame(rows, columns=["trainee", "by", "cell", "clips", "rate", "rest", "z"])
    print(f"\n2. The {TOP} cells that stand out most among {len(R)} in the first half, then the same cells in the second"
          f"\n   (chance alone would give a largest z of about {norm.isf(.5 / len(R)):.1f}; to confirm, z must pass {norm.isf(.05 / TOP):.1f})")
    for _, r in R.reindex(R.z.abs().sort_values(ascending=False).index).head(TOP).iterrows():
        g = B[B.trainee == r.trainee]
        inside = (g[r.by] == list(r.cell)).all(axis=1)
        ra, rr, z = excess(g[inside], g[~inside])
        print(f"  {'trainee' if r.trainee else 'technicians':11s} {dict(zip(r.by, r.cell))}: {r.rate:.3f} against {r.rest:.3f}, z {r.z:+.1f}"
              f" | second half {ra:.3f} against {rr:.3f}, z {z:+.1f}")

    print("\n3. Where the CNN is at least 97% sure: label minus what it heard, % of clips")
    for name, H in (("first half", A), ("second half", B)):
        s = H[H.sure >= .97]
        print(name, pd.crosstab(s.trainee, s.off.clip(-3, 3), normalize="index").mul(100).round(2).to_string(), sep="\n")
    mid = L.heard.between(1, 5)  # at 0 and 6 a slip can only go one way
    print("Trainee, 1 to 5 heard. Rates up and down, and p-values for each half:")
    for by, test in dict(extra=L.extra > 0, clicks=L.clicks > 6, first=L["first"], last=L["last"], closest=L.closest,
                         heard=L.heard).items():
        for way in ("up", "down"):
            g = L.assign(slip=L[way], cut=test)[mid & L.trainee]
            print(f"  {by:8s}{way:5s}", {str(k): round(rate(x), 3) for k, x in g.groupby("cut")},
                  *(f"{uneven(g[h[mid & L.trainee]], "cut"):.3f}" for h in (half, ~half)))

    print("\n4. Runs in recording_id order (trainee clips; p by shuffling)")
    g = L[L.trainee].sort_index()
    r = rate(g)
    c = (r * g.slip / ((1 - r) * g.right + r * g.slip)).values - r
    rng = np.random.default_rng(0)

    def runs(c):
        blocks = [np.var([b.mean() for b in np.array_split(c, n)]) for n in (10, 50, 200)]
        return np.array([(c[1:] * c[:-1]).mean(), sum((c[k:] * c[:-k]).mean() for k in range(1, 11)), *blocks])
    real, fake = runs(c), np.array([runs(rng.permutation(c)) for _ in range(2000)])
    names = ["next clip", "next ten", "10 blocks", "50 blocks", "200 blocks"]
    print("  " + ", ".join(f"{n} {v:.3f}" for n, v in zip(names, (fake >= real).mean(0))))

    print("\n5. Do the technicians slip at all? CNN at least 97% sure of 0 or 6, where a slip can only go one way")
    for who, g in L[(L.sure >= .97) & L.heard.isin([0, 6])].groupby("technician"):
        k, n = (g.off.abs() == 1).sum(), len(g)
        print(f"  {who}: {k} of {n} labels are one off = {k / n:.2%} (95% range up to {beta.ppf(.975, k + 1, n - k):.2%})")
    compare(N.load())


if __name__ == "__main__":
    with open(N.HERE / "patterns.txt", "w") as out, redirect_stdout(out):
        main()
