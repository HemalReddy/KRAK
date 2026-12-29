"""Which clicks count towards digits_correct?  python explore/tick_features.py

Takes a seeded random sample of clips, finds the clicks that ring at the brand's own
pitch, measures each one, then tests simple counting rules against the labels.
Settings are chosen on one half of the sample and scored on the other half.
Only reads the dataset. Writes tick_test.png and tick_results.csv next to itself.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.optimize import minimize
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "krak_dataset"
FS, SEED, PER_BRAND = 16000, 7, 1500
MICS = ["lab_condenser", "contact_piezo", "phone"]
# Where each brand's clicks ring (Hz), read off spectrograms.
BANDS = {"A": [(120, 260)], "B": [(2850, 3800), (4500, 6000)],
         "C": [(980, 1330), (1530, 1980)], "X": [(560, 950)]}
DETECT = [4, 5, 6, 7, 8, 10, 12, 14]  # candidate "how sudden is a click" thresholds (dB)


def bandpass(lo, hi, order=2):
    return butter(order, (lo, hi), "bp", fs=FS, output="sos")


RING = {b: [bandpass(*z) for z in zs] for b, zs in BANDS.items()}
TAIL = bandpass(6650, 6950, 3)
SIDES = [bandpass(6150, 6450, 3), bandpass(7150, 7450, 3)]
HIGH = butter(3, 3800, "hp", fs=FS, output="sos")


def energy(sos, a):
    """Running sum of band energy, so any window's mean is one subtraction."""
    return np.concatenate([[0], np.cumsum(sosfiltfilt(sos, a) ** 2)])


def mean_in(c, start, n):
    a, b = np.clip(start, 0, len(c) - 1), np.clip(start + n, 0, len(c) - 1)
    return (c[b] - c[a]) / np.maximum(b - a, 1)


def measure(a, brand, mic):
    """One row per candidate click in waveform a."""
    n = int(FS * (0.010 if brand == "A" else 0.007))
    steps, rise, rings = np.arange(0, len(a), 16), 0, []
    use = RING[brand][:1] if mic == "phone" else RING[brand]  # the phone loses high pitches
    for sos in use:
        c = energy(sos, a)
        bg = np.percentile(mean_in(c, np.arange(0, len(a) - n, n), n), 30) + 1e-10
        rise = rise + 10 * np.log10((mean_in(c, steps, n) + 3 * bg) / (mean_in(c, steps - n, n) + 3 * bg))
        rings.append((c, bg))
    rise = rise / len(use)  # dB jump in ring energy, after versus before
    p, _ = find_peaks(rise, height=DETECT[0], distance=22)
    on, jump, (c, bg) = steps[p], rise[p], rings[0]
    if not len(on):
        return []
    tail, side, high = energy(TAIL, a), [energy(s, a) for s in SIDES], sosfiltfilt(HIGH, a)
    o, w = int(.004 * FS), int(.030 * FS)  # tail window: 4 to 34 ms after the click
    t = mean_in(tail, on + o, w) + 1e-11
    tail_side = 10 * np.log10(t / (sum(mean_in(s, on + o, w) for s in side) / 2 + 1e-11))
    tail_bg = 10 * np.log10(t / (np.median(mean_in(tail, np.arange(0, len(a) - w, w), w)) + 1e-11))
    strong, freqs = on[jump >= 6], np.fft.rfftfreq(8192, 1 / FS)
    lo, hi = BANDS[brand][0]
    mask, out = (freqs > lo) & (freqs < hi), []
    for k, q in enumerate(on):
        env = mean_in(c, q + np.arange(0, int(.15 * FS), 16), 64)
        top = env[:12].argmax()
        fell = np.where(env[top:] < env[top] / 10)[0]
        later = strong[strong > q + 300]
        # Ring duration: ms from ring peak until 10 dB down, or until the next click if sooner.
        limit = (later[0] - q) / 16 - top if len(later) else 150
        dur = min(fell[0] if len(fell) else 150, max(limit, 0))
        seg = a[q + 32:q + 32 + w]
        spec = abs(np.fft.rfft(seg * np.hanning(len(seg)), 8192)) if len(seg) > 100 else np.ones(4097)
        cut = slice(max(q - 32, 0), q + 160)
        out.append(dict(time=q / FS, jump=jump[k], height=abs(a[cut]).max(), high_height=abs(high[cut]).max(),
                        ring_db=10 * np.log10(env[top] / bg), duration=dur, tail_db=tail_side[k],
                        tail_bg=tail_bg[k], pitch=freqs[mask][spec[mask].argmax()]))
    return out


def read(folder, rid):
    return wavfile.read(DATA / folder / "recordings" / f"{rid}.wav")[1] / 32768


def work(rows):
    out, spec = [], []
    for folder, rid, brand, mic in rows:
        a = read(folder, rid)
        found = measure(a, brand, mic)
        out += [dict(d, recording_id=rid) for d in found]
        quiet = np.lib.stride_tricks.sliding_window_view(a, 512)[::256] * np.hanning(512)
        base = np.median(abs(np.fft.rfft(quiet)) ** 2, 0)
        for d in found:
            q = int(d["time"] * FS) + 96
            if d["jump"] >= 6 and q + 512 <= len(a):
                spec.append((brand, mic, (10 * np.log10(abs(np.fft.rfft(a[q:q + 512] * np.hanning(512))) ** 2 / base)).astype("f4")))
    return out, spec


# Each idea: (feature, side that counts). "ge" counts clicks at or above the threshold.
IDEAS = {"count all clicks": None,
         "height: taller count": ("height", "ge"), "height: shorter count": ("height", "lt"),
         "duration: longer count": ("duration", "ge"), "duration: shorter count": ("duration", "lt"),
         "tail: tailed count": ("tail_db", "ge"), "tail: UNtailed count": ("tail_db", "lt"),
         "exploratory: lower pitch count": ("pitch", "lt"), "exploratory: earlier count": ("time", "lt"),
         "exploratory: pitch+time+duration": ("wrongness", "lt")}


def count(clicks, ids, detect, idea, th):
    keep = clicks.jump.values >= detect
    if idea:
        v = clicks[idea[0]].values
        keep = keep & ((v >= th) if idea[1] == "ge" else (v < th))
    return np.bincount(clicks.row.values[keep], minlength=ids.max() + 1)[ids]


def candidates(clicks, idea):
    if not idea:
        return [np.nan]
    if idea[0] == "tail_db":
        return [2, 3, 4, 5, 6, 8, 10]
    return np.unique(np.percentile(clicks[idea[0]], np.arange(5, 100, 5)))


def fit(clicks, clips, idea):
    """Best (detect, threshold) on the tuning clips by exact matches."""
    y, ids, best = clips.digits_correct.values, clips.row.values, (-1,)
    for d in DETECT:
        for th in candidates(clicks, idea):
            p = count(clicks, ids, d, idea, th)
            s = (p == y).mean() - .001 * abs(p - y).mean()  # ties: smaller average error
            if s > best[0]:
                best = (s, d, th)
    return best[1:]


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return m - h, m + h


def score(brand, mic, idea, y, p, **extra):
    k = int((p == y).sum())
    lo, hi = wilson(k, len(y))
    r = np.corrcoef(p, y)[0, 1] if p.std() > 0 and y.std() > 0 else np.nan
    return dict(brand=brand, mic=mic, idea=idea, test_clips=len(y), exact=k / len(y), exact_low95=lo, exact_high95=hi,
                within_one=(abs(p - y) <= 1).mean(), correlation=r, mean_predicted=p.mean(), mean_label=y.mean(), **extra)


def auc(x, g):
    r = rankdata(x)
    return (r[g].sum() - g.sum() * (g.sum() + 1) / 2) / (g.sum() * (~g).sum())


def main():
    kinds = {"firmware": str}
    train = pd.read_csv(DATA / "train/labels.csv", dtype=kinds).assign(folder="train")
    xs = pd.read_csv(DATA / "brand_x_examples/labels.csv", dtype=kinds).assign(folder="brand_x_examples")
    clips = pd.concat([train[train.safe_brand == b].sample(PER_BRAND, random_state=SEED) for b in "ABC"] + [xs],
                      ignore_index=True)
    clips["row"] = np.arange(len(clips))
    clips["tune"] = False
    rng = np.random.default_rng(SEED)
    for _, g in clips.groupby(["safe_brand", "mic"]):
        clips.loc[rng.permutation(g.index)[:len(g) // 2], "tune"] = True
    rows = clips[["folder", "recording_id", "safe_brand", "mic"]].values.tolist()
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 2))) as ex:
        parts = list(ex.map(work, [rows[i:i + 120] for i in range(0, len(rows), 120)]))
    clicks = pd.DataFrame([d for p, _ in parts for d in p]).merge(
        clips[["recording_id", "row", "safe_brand", "mic", "tune"]], on="recording_id")

    print("== Where is the tail? 90th-percentile spectrum 6-38 ms after clicks, dB over background, 5-7.9 kHz")
    f = np.fft.rfftfreq(512, 1 / FS)
    zone = (f > 5000) & (f < 7900)
    for b in "ABCX":
        for m in MICS:
            s = np.array([v for _, ss in parts for bb, mm, v in ss if (bb, mm) == (b, m)])
            hi = np.percentile(s, 90, axis=0)[zone]
            pk, pr = find_peaks(hi, prominence=2)
            print(f"  {b} {m:14s} clicks={len(s):5d}",
                  [f"{f[zone][i]:.0f} Hz (+{q:.1f} dB)" for i, q in zip(pk, pr["prominences"])] or "no peak")

    # "wrongness": logistic model learnt from which clicks have a tail on the lab mic (tuning half only).
    clicks["wrongness"] = 0.0
    print("== Lab mic, tuning half: tailed vs untailed clicks (AUC 0.5 = no difference)")
    for b in "ABCX":
        sel = clicks.safe_brand == b
        lab = clicks[sel & (clicks.mic == "lab_condenser") & clicks.tune & (clicks.jump >= 6)]
        g = lab.tail_db.values >= 5
        print(f"  {b} tailed {g.sum()}/{len(g)}",
              {c: round(auc(lab[c], g), 2) for c in ("height", "high_height", "ring_db", "duration", "pitch", "time")})
        cols = ["pitch", "time", "duration"]
        mu, sd = lab[cols].mean(), lab[cols].std()
        X = np.c_[np.ones(len(lab)), (lab[cols] - mu) / sd]
        w = minimize(lambda w: np.logaddexp(0, -(2 * g - 1) * (X @ w)).mean() + .001 * w @ w, np.zeros(4)).x
        clicks.loc[sel, "wrongness"] = np.c_[np.ones(sel.sum()), (clicks.loc[sel, cols] - mu) / sd] @ w

    results, preds = [], {}
    for b in "ABCX":
        test = clips[(clips.safe_brand == b) & ~clips.tune]
        tune = clips[(clips.safe_brand == b) & clips.tune]
        # A, B, C: settings per mic. X has too few clips, so one setting for all mics.
        groups = [[m] for m in MICS] if b != "X" else [MICS]
        common = tune.digits_correct.mode()[0]
        for name, idea in {"always guess commonest label": "base", **IDEAS}.items():
            pred, used = pd.Series(common, index=test.index), {}
            if idea != "base":
                for ms in groups:
                    k = clicks[(clicks.safe_brand == b) & clicks.mic.isin(ms)]
                    d, th = fit(k[k.tune], tune[tune.mic.isin(ms)], idea)
                    part = test[test.mic.isin(ms)]
                    pred[part.index] = count(k, part.row.values, d, idea, th)
                    used.update({m: f"jump>={d}" + (f", {idea[0]} {'>=' if idea[1] == 'ge' else '<'} {th:.4g}" if idea else "")
                                 for m in ms})
            preds[b, name] = pred
            results.append(score(b, "all", name, test.digits_correct.values, pred.values, settings=""))
            for m in MICS:
                i = test.index[test.mic == m]
                results.append(score(b, m, name, test.digits_correct[i].values, pred[i].values, settings=used.get(m, "")))
    # X with settings borrowed from A, B, C (lab mic), so all of its lab clips are a fair test.
    lab_fit = [fit(clicks[(clicks.safe_brand == b) & (clicks.mic == "lab_condenser") & clicks.tune],
                   clips[(clips.safe_brand == b) & (clips.mic == "lab_condenser") & clips.tune],
                   IDEAS["tail: UNtailed count"]) for b in "ABC"]
    d, th = np.median([z[0] for z in lab_fit]), np.median([z[1] for z in lab_fit])
    xl = clips[(clips.safe_brand == "X") & (clips.mic == "lab_condenser")]
    xp = count(clicks[clicks.safe_brand == "X"], xl.row.values, d, IDEAS["tail: UNtailed count"], th)
    results.append(score("X", "lab_condenser", "tail: UNtailed count (settings from A,B,C)", xl.digits_correct.values, xp,
                         settings=f"jump>={d:g}, tail < {th:g}"))
    res = pd.DataFrame(results)
    res.round(4).to_csv(HERE / "tick_results.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_columns", 20)
    for m in ["all"] + MICS:
        print(f"== Test half, mic: {m}  (exact / within one / correlation)")
        q = res[res.mic == m]
        cell = q.apply(lambda r: f"{r.exact:.2f} / {r.within_one:.2f} / {r.correlation:.2f}", axis=1)
        print(q.assign(cell=cell).pivot(index="idea", columns="brand", values="cell")
              .reindex(q.idea.unique()).fillna("").to_string())
    print(q.groupby("brand").test_clips.max().to_dict(), "phone test clips;",
          res[(res.brand == "X") & res.idea.str.contains("UN|commonest")]
          [["mic", "idea", "test_clips", "exact", "exact_low95", "exact_high95"]].round(2).to_string())
    print("settings\n", res[res.idea.str.contains("UNtailed") & (res.mic != "all")]
          [["brand", "mic", "settings"]].to_string())

    name = "tail: UNtailed count"
    t = pd.concat([clips.loc[preds[b, name].index].assign(p=preds[b, name]) for b in "ABC"])
    t = t[t.mic == "lab_condenser"].assign(miss=lambda z: z.p != z.digits_correct,
                                           far=lambda z: abs(z.p - z.digits_correct) > 1)
    print("== Lab mic, untailed rule: mismatch by technician\n",
          t.groupby(["safe_brand", "technician"])[["miss", "far"]].agg(["mean", "count"]).round(3).to_string(),
          "\n", t.groupby("technician")[["miss", "far"]].mean().round(3).to_string())

    demo = pd.DataFrame(measure(read("train", "train_000162"), "C", "lab_condenser"))
    print("== train_000162, every candidate\n", demo.round(3).to_string())
    draw(demo[demo.jump >= 6].reset_index(drop=True), clips, preds, name, xl, xp, res)


def draw(demo, clips, preds, name, xl, xp, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("b", ["#fcfcfb", "#86b6ef", "#2a78d6", "#0d2f5e"])
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig = plt.figure(figsize=(15, 13), layout="constrained", facecolor="#fcfcfb")
    grid = fig.add_gridspec(3, 4, height_ratios=[1, 1.2, 1.5])
    a = read("train", "train_000162")
    w, s = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :])
    w.plot(np.arange(len(a)) / FS, a, color="#2a78d6", lw=.6)
    for k, r in demo.iterrows():
        w.text(r.time, .56, f"{k + 1}\n{'6.8 kHz tail' if r.tail_db >= 5 else 'no tail'}", ha="center", va="bottom",
               fontweight="bold")
        w.axvline(r.time, color="#898781", lw=.8, ls=":")
        s.text(r.time - .006, 7.5, str(k + 1), ha="right", va="center", fontweight="bold")
        if r.tail_db >= 5:
            s.annotate("tail", (r.time + .035, 6.8), (r.time + .07, 5.8), arrowprops=dict(arrowstyle="->", color="#0b0b0b"))
    w.set(ylim=(-.55, .85), xlim=(0, 1.25), ylabel="Amplitude")
    w.set_title("Brand C, train_000162, label 3: numbered clicks", loc="left", fontweight="bold")
    w.spines[["top", "right"]].set_visible(False)
    F = np.lib.stride_tricks.sliding_window_view(a, 256)[::32] * np.hanning(256)
    P = 10 * np.log10(abs(np.fft.rfft(F, 512)) ** 2 + 1e-12)
    im = s.imshow((P - np.median(P, 0)).T, origin="lower", aspect="auto", extent=(.008, 1.242, 0, 8), vmin=3, vmax=35,
                  cmap=blues)
    s.set(xlim=(0, 1.25), xlabel="Time (seconds)", ylabel="Frequency (kHz)")
    fig.colorbar(im, ax=s, label="dB above clip's own background", pad=.01)
    for j, b in enumerate("ABCX"):
        ax = fig.add_subplot(grid[2, j])
        if b == "X":
            y, p = xl.digits_correct.values, xp
        else:
            q = clips.loc[preds[b, name].index]
            i = q.index[q.mic == "lab_condenser"]
            y, p = q.digits_correct[i].values, preds[b, name][i].values
        H = np.zeros((9, 7))
        np.add.at(H, (np.minimum(p, 8), y), 1)
        ax.imshow(H, origin="lower", cmap=blues, vmin=0, vmax=max(H.max(), 1), aspect="auto")
        for (u, v), n in np.ndenumerate(H):
            if n:
                ax.text(v, u, int(n), ha="center", va="center", color="white" if n > H.max() * .5 else "#0b0b0b")
        ax.plot([-.5, 6.5], [-.5, 6.5], color="#898781", lw=1, ls="--")
        ax.set(xlabel="Label (digits_correct)", xticks=range(7), yticks=range(9), yticklabels=[*range(8), "8+"])
        ax.set_title(f"Brand {b}: {np.mean(p == y):.0%} exact, {len(y)} clips", loc="left", fontweight="bold")
        if j == 0:
            ax.set_ylabel("Clicks WITHOUT a tail (predicted)")
    fig.suptitle("Do clicks without a 6.8 kHz tail match the label?  Bottom row: lab-mic clips not used for tuning; dashed line = perfect match", fontsize=12)
    fig.savefig(HERE / "tick_test.png", dpi=110)


if __name__ == "__main__":
    main()
