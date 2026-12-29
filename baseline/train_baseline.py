"""First baseline: predict digits_correct (0 to 6) with a probability for each count.

    python baseline/features.py                 once, makes the features and the split
    python baseline/train_baseline.py           compare settings on the validation clips
    python baseline/train_baseline.py --final   score the chosen settings on the test clips

The test clips are for one look at the end. If you try things on them again and again,
you slowly pick what suits those clips, and the score stops being honest.
Some labels are wrong on purpose, so a score here is "agreement with the labels",
not true accuracy. Even a perfect model would not reach 100%.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402

# Settings tried on validation. The winner of each kind is written in CHOSEN.
LINEAR = [dict(C=c) for c in (.003, .03, .3)]
TREES = [dict(learning_rate=.05, max_leaf_nodes=l, min_samples_leaf=m, l2_regularization=5.0)
         for l, m in ((7, 40), (15, 40), (31, 80))]
CHOSEN = dict(linear=dict(C=.03, energy=True), trees=dict(TREES[2], max_iter=275, energy=True))
FEW, FEW_WEIGHT, SEEDS = 60, 10.0, 5  # 60 clips of a new brand, each counted 10 times


def columns(table, energy):
    return [c for c in table if energy or not c.startswith("e") or "_" not in c]


def inputs(table, labels, brand=True, mic=True, energy=True):
    """Feature matrix, plus yes/no columns for brand and mic."""
    parts = [table[columns(table, energy)].values]
    if brand:
        parts.append(np.c_[[labels.safe_brand == b for b in "ABCX"]].T)
    if mic:
        parts.append(np.c_[[labels.mic == m for m in F.MICS]].T)
    return np.hstack(parts).astype("f4")


def make(kind, **s):
    if kind == "linear":
        # Missing clicks become 0. Scaling matters: a linear model treats units literally.
        return make_pipeline(SimpleImputer(strategy="constant", fill_value=0), StandardScaler(),
                             LogisticRegression(C=s["C"], max_iter=300))
    return HistGradientBoostingClassifier(early_stopping=False, random_state=0,
                                          **{k: v for k, v in s.items() if k != "energy"})


def train(kind, X, y, settings, weight=None):
    m = make(kind, **settings)
    # A column with no values at all (such as the gap before click 1) teaches nothing and upsets the trees.
    X = np.where(np.isnan(X).all(0), 0, X)
    if weight is None:
        return m.fit(X, y)
    return m.fit(X, y, **({"logisticregression__sample_weight": weight} if kind == "linear" else {"sample_weight": weight}))


def probs(model, X):
    """7 columns, one per count, even if training never saw some count."""
    p = np.zeros((len(X), 7))
    p[:, model.classes_.astype(int)] = model.predict_proba(X)
    return np.clip(p, 1e-6, 1) / np.clip(p, 1e-6, 1).sum(1, keepdims=True)


def score(y, p=None, pred=None):
    """Exact match, within one and log loss. Log loss punishes confident mistakes; lower is better."""
    pred = p.argmax(1) if pred is None else pred
    n, k = len(y), int((pred == y).sum())
    lo, hi = F.tf.wilson(k, n)
    return dict(clips=n, exact=k / n, exact_low95=lo, exact_high95=hi, within_one=(abs(pred - y) <= 1).mean(),
                log_loss=-np.log(p[np.arange(n), y]).mean() if p is not None else np.nan)


def validate(d, L, tr, va):
    y = L.digits_correct.values

    def one(kind, s, energy):
        X = inputs(d["mic"], L, energy=energy)
        if kind == "linear":
            r = score(y[va], probs(train(kind, X[tr], y[tr], s), X[va]))
            return dict(kind=kind, energy=energy, **s, exact=r["exact"], within_one=r["within_one"], log_loss=r["log_loss"])
        m = train(kind, X[tr], y[tr], dict(s, max_iter=300))
        # staged: the model after 10, 20, ... rounds, so one fit tells us when to stop
        ll = [(score(y[va], p), i + 1) for i, p in enumerate(m.staged_predict_proba(X[va])) if (i + 1) % 25 == 0]
        r, i = min(ll, key=lambda z: z[0]["log_loss"])
        return dict(kind=kind, energy=energy, **s, max_iter=i, exact=r["exact"], within_one=r["within_one"],
                    log_loss=r["log_loss"])

    jobs = [(k, s, e) for e in (True, False) for k, ss in (("linear", LINEAR), ("trees", TREES)) for s in ss]
    with joblib.parallel_config("loky", inner_max_num_threads=2):
        out = joblib.Parallel(n_jobs=6)(joblib.delayed(one)(*j) for j in jobs)
    print(pd.DataFrame(out).sort_values("log_loss").round(4).to_string(index=False))


def final(d, L, tr, te):
    y, rows = L.digits_correct.values, []
    isx = (L.safe_brand == "X").values

    def add(test, name, idx, p=None, pred=None, split=True, **extra):
        groups = [("all", "all", np.ones(len(idx), bool))]
        if split:
            B, M = L.safe_brand.values[idx], L.mic.values[idx]
            groups += [(b, "all", B == b) for b in np.unique(B)] + [("all", m, M == m) for m in F.MICS]
            groups += [(b, m, (B == b) & (M == m)) for b in np.unique(B) for m in F.MICS]
        for b, m, g in groups:
            if g.any():
                rows.append(dict(test=test, model=name, brand=b, mic=m, **extra,
                                 **score(y[idx][g], None if p is None else p[g], None if pred is None else pred[g])))

    # --- 1. Main test: simple baselines, then the models
    share = np.bincount(y[tr], minlength=7) / len(tr)
    add("main", "commonest label", te, p=np.tile(share, (len(te), 1)))
    clicks = d["clicks"].merge(L.assign(row=np.arange(len(L)))[["recording_id", "row", "safe_brand", "mic"]],
                               on="recording_id")
    idea, rule = F.tf.IDEAS["tail: UNtailed count"], np.zeros(len(L), int)
    for b in "ABC":
        for m in F.MICS:
            g = ((L.safe_brand == b) & (L.mic == m)).values
            t, e = tr[g[tr]], te[g[te]]
            k = clicks[(clicks.safe_brand == b) & (clicks.mic == m)]
            tune = pd.DataFrame(dict(digits_correct=y[t], row=t))
            dt, th = F.tf.fit(k[k.row.isin(t)], tune, idea)
            rule[e] = F.tf.count(k, e, dt, idea, th)
    add("main", "tail-free rule", te, pred=rule[te])
    jobs = {(k, v): (k, inputs(d[v], L, mic=v == "mic", energy=CHOSEN[k]["energy"])) for k in ("linear", "trees")
            for v in ("mic", "nomic")}

    def fit_main(k, X):
        m = train(k, X[tr], y[tr], CHOSEN[k])
        return m, probs(m, X[te])

    with joblib.parallel_config("loky", inner_max_num_threads=4):
        fitted = dict(zip(jobs, joblib.Parallel(n_jobs=4)(joblib.delayed(fit_main)(*j) for j in jobs.values())))
    for (k, v), (_, p) in fitted.items():
        add("main", k + ("" if v == "mic" else " (no mic)"), te, p=p)
    best = fitted["trees", "mic"][1]
    joblib.dump({f"{k}_{v}": m for (k, v), (m, _) in fitted.items()} | dict(chosen=CHOSEN), HERE / "model.joblib",
                compress=3)

    # --- 2. New brand. Brand columns are dropped, because the model can't know a brand it never saw.
    XT = inputs(d["mic"], L, brand=False, energy=CHOSEN["trees"]["energy"])

    def new_brand(b, seed):
        B = L.safe_brand.values
        base, test = tr[B[tr] != b], te[B[te] == b]
        w = np.ones(len(base))
        if seed is not None:
            few = np.random.default_rng(seed).choice(tr[B[tr] == b], FEW, replace=False)
            base, w = np.r_[base, few], np.r_[w, np.full(FEW, FEW_WEIGHT)]
        return test, probs(train("trees", XT[base], y[base], CHOSEN["trees"], w), XT[test])

    # --- 3. Real X clips: 5-fold cross-validation, repeated, nothing tuned on X
    xi, abc = np.where(isx)[0], np.where(~isx)[0]
    base = np.setdiff1d(abc, te)  # the X test may use validation clips too

    def x_fold(seed, fit_part, test_part):
        i = np.r_[base, xi[fit_part]]
        w = np.r_[np.ones(len(base)), np.full(len(fit_part), FEW_WEIGHT)]
        return seed, test_part, probs(train("trees", XT[i], y[i], CHOSEN["trees"], w), XT[xi[test_part]])

    folds = [(s, a, b) for s in range(3) for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(xi, y[xi])]
    tasks = [joblib.delayed(new_brand)(b, s) for b in "ABC" for s in [None, *range(SEEDS)]]
    tasks += [joblib.delayed(x_fold)(-1, np.array([], int), np.arange(len(xi)))]
    tasks += [joblib.delayed(x_fold)(*f) for f in folds]
    with joblib.parallel_config("loky", inner_max_num_threads=1):  # many small jobs side by side
        got = joblib.Parallel(n_jobs=12)(tasks)
    for (b, s), (idx, p) in zip([(b, s) for b in "ABC" for s in [None, *range(SEEDS)]], got):
        add("new brand", "trees, never saw brand" if s is None else f"trees + {FEW} clips", idx, p=p, seed=s,
            split=s is None)
        if s is None:
            del rows[-8]  # with one brand, the "all brands" row repeats the brand's own row
        else:
            rows[-1]["brand"] = b
    zero, cv = got[3 * (SEEDS + 1)], got[3 * (SEEDS + 1) + 1:]
    add("real X", "trees, never saw X", xi, p=zero[2])
    for s in range(3):
        p = np.zeros((len(xi), 7))
        for ss, part, q in cv:
            if ss == s:
                p[part] = q
        add("real X", "trees + X, 5-fold", xi, p=p, seed=s)
    add("real X", "commonest label", xi, p=np.tile(share, (len(xi), 1)), split=False)

    # --- 4. Calibration: when the model says 60%, does it match about 60% of the time?
    conf, hit = best.max(1), best.argmax(1) == y[te]
    bins = np.clip((conf * 10).astype(int), 0, 9)
    cal = pd.DataFrame([dict(test="calibration", model="trees", brand="all", mic="all", clips=int((bins == i).sum()),
                             confidence_bin=f"{i / 10:.1f}-{(i + 1) / 10:.1f}", stated=conf[bins == i].mean(),
                             exact=hit[bins == i].mean()) for i in range(10) if (bins == i).any()])
    res = pd.concat([pd.DataFrame(rows), cal], ignore_index=True)
    res.round(4).to_csv(HERE / "results.csv", index=False)
    cm = np.zeros((7, 7), int)
    np.add.at(cm, (y[te], best.argmax(1)), 1)
    report(res, cm, cal, (cal.clips * abs(cal.stated - cal.exact)).sum() / cal.clips.sum())
    draw(res, cm, cal)


def report(res, cm, cal, ece):
    q = res[res.test == "main"]
    for col in ("exact", "within_one", "log_loss"):
        print(f"== Main test: {col}")
        print(q.assign(g=q.brand + " / " + q.mic).pivot(index="g", columns="model", values=col).round(3).to_string())
    print("== Confusion (row = label, column = prediction)\n", pd.DataFrame(cm).to_string())
    print("== Calibration, average gap", round(ece, 4), "\n",
          cal[["confidence_bin", "clips", "stated", "exact"]].round(3).to_string())
    n = res[(res.test == "new brand") & (res.mic == "all")]
    print("== New brand\n", n.groupby(["brand", "model"])[["exact", "within_one", "log_loss"]]
          .agg(["mean", "min", "max"]).round(3).to_string())
    print("== Real X\n", res[res.test == "real X"][["model", "seed", "brand", "mic", "clips", "exact", "exact_low95",
                                                    "exact_high95", "within_one", "log_loss"]].round(3).to_string())


def draw(res, cm, cal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("b", ["#fcfcfb", "#86b6ef", "#2a78d6", "#0d2f5e"])
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig = plt.figure(figsize=(14, 11), layout="constrained", facecolor="#fcfcfb")
    grid = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(grid[0, :])
    q = res[(res.test == "main") & (res.brand != "all") & (res.mic != "all")]
    names = [(b, m) for b in "ABC" for m in F.MICS]
    show = [("commonest label", "#c3c2b7"), ("tail-free rule", "#eda100"), ("linear", "#1baf7a"), ("trees", "#2a78d6")]
    for j, (model, color) in enumerate(show):
        v = [q[(q.model == model) & (q.brand == b) & (q.mic == m)].exact.item() for b, m in names]
        x = np.arange(9) + (j - 1.5) * .2
        ax.bar(x, v, .18, color=color, label=model)
        if model == "trees":
            for a, b in zip(x, v):
                ax.text(a, b + .01, f"{b:.0%}", ha="center", fontsize=9)
    ax.set_xticks(range(9), [f"{b}\n{m}" for b, m in names])
    ax.set(ylim=(0, 1), ylabel="Exact match with label")
    ax.set_title("Test clips: exact match by brand and microphone (some labels are wrong, so 100% is not possible)",
                 loc="left", fontweight="bold")
    ax.legend(ncols=4, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax = fig.add_subplot(grid[1, 0])
    share = cm / cm.sum(1, keepdims=True)
    ax.imshow(share, cmap=blues, vmin=0, vmax=1)
    for (i, j), n in np.ndenumerate(cm):
        ax.text(j, i, n, ha="center", va="center", color="white" if share[i, j] > .4 else "#0b0b0b")
    ax.set(xlabel="Predicted count", ylabel="Label", xticks=range(7), yticks=range(7))
    ax.set_title("Trees: confusion matrix (clips; shade = share of row)", loc="left", fontweight="bold")
    ax = fig.add_subplot(grid[1, 1])
    ax.plot([0, 1], [0, 1], color="#898781", ls="--", lw=1)
    ax.plot(cal.stated, cal.exact, "o-", color="#2a78d6", lw=2, ms=8)
    for r in cal.itertuples():
        ax.annotate(f"{r.clips}", (r.stated, r.exact), xytext=(8, -12), textcoords="offset points", fontsize=9)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence the model states", ylabel="Share that match the label")
    ax.set_title("Trees: reliability (numbers = clips; dashed = perfect)", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "results.png", dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="score on the test clips (do this once)")
    args = ap.parse_args()
    d = joblib.load(HERE / "features_cache.joblib")
    L = d["labels"]
    split = L.recording_id.map(pd.read_csv(HERE / "split.csv").set_index("recording_id").split).values
    tr, va, te = (np.where(split == s)[0] for s in ("train", "validation", "test"))
    final(d, L, tr, te) if args.final else validate(d, L, tr, va)


if __name__ == "__main__":
    main()
