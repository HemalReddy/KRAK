"""EXPERIMENT: do the CNNs hear better after also learning from the recordings of official run 1?

    python cnn/official.py data        opened safes -> cnn/.cache/official/ (pictures and a table)
    python cnn/official.py X 3 5       X's CNNs; workers, threads each. Run again to carry on after a stop
    python cnn/official.py ABC 4 4     the CNNs for A, B and C
    python cnn/official.py simulate X 8     marks in simulated safes, from the answers above
    python cnn/official.py final 4 4        CNNs for play.py --models weights_run1, from all of run 1

Needs the run's clips and true counts in clips/, which is not in git: unpack run226_clips.zip there, or make
them from play_logs/ with run_info.py, which says how the counts are known. "data" and "final" also need
baseline/features.py and cnn/data.py. X needs align_average.py as well, and ABC change_test.py both.

Hemal reports that learning from these recordings is allowed. It is a separate experiment, so nothing here
touches weights/, which play.py uses unless told otherwise.

A fifth of the safes per brand is held out, chosen before any training. A recording that was also played
in a held-out safe is never trained on. Each version changes one thing from the one before:
  tuned    today's X recipe (train without X, then tune), but tuned on the official X clips as well
  joint    X learnt together with A, B and C from the start. Each brand is a quarter of every epoch, as
           X has fewer clips but matters most
  plain    joint, without lining up the ring pitches: that was for a brand with only 60 clips
  abc      the A, B and C recipe on the training clips and the official ones. Compared with the same
           recipe without them (change/both), so the validation clips can judge it too

Judged as the search uses the answers: how common each count was in training is divided out, and 6 is
impossible because the safe stayed shut. The main measure is log loss, with ranges from redrawing safes.

Result for X (official_X.csv): every version beats today's CNNs on the held-out safes, and "joint" is best:
74.3 -> 80.8% exact, log loss 0.650 -> 0.502, and about 6 more marks per X safe in the simulator.
Result for A, B and C (official_ABC.csv): a small gain, clear only on the 2,999 validation clips: 79.7 ->
80.5% exact, log loss 0.537 -> 0.518. On the held-out safes it could be chance: 79.3 -> 79.9%.
The final CNNs are "joint" for X and "abc" with the validation clips too, as in weights/. They learnt from
every recording of run 1, held-out safes included, so nothing here can measure them.
"""
import hashlib
import json
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile

import align_test as A
import change_test as C
import data as D
import evaluate as E
import train as T

ROOT, OUT, RUN = T.HERE.parent, T.CACHE / "official", 226
sys.path.insert(0, str(ROOT / "search"))
from search import DIGITS, MAX_GUESSES, Search, marks, shared_digits  # noqa: E402

REPEATS = {"A": .26, "B": .16, "C": .18, "X": .21}  # share of run 1's clips also played in another of its safes
SEEDS = {"tuned": 3, "joint": 3, "plain": 3, "abc": 4}


def sound(path):
    """A fingerprint of the samples, to find recordings that were played more than once."""
    return hashlib.sha256(wavfile.read(path)[1].tobytes()).hexdigest()


def recordings(run):
    """A run's clips in the order they were played, with their true counts. Safes that stayed shut have none."""
    d = pd.read_csv(ROOT / f"clips/run{run}_info.csv").dropna(subset="ticks")
    d["digits_correct"] = d.ticks.astype(int)
    d["recording_id"] = d.file.str.extract(r"_(safe\d+_\d+)\.wav")[0]
    d["safe"] = d.recording_id.str.extract(r"safe(\d+)_")[0].astype(int)
    d["sound"] = [sound(ROOT / f"clips/run{run}/{f}") for f in d.file]
    return d


def held_out(d):
    """A fifth of the safes per brand."""
    rng, safes = np.random.default_rng(0), d.drop_duplicates("safe")
    return np.concatenate([rng.permutation(g.safe)[:round(len(g) / 5)] for _, g in safes.groupby("safe_brand")])


def write_data(clips, old, files, folder):
    """Save the table, and pictures in the same order: the old ones, then those of the run's files."""
    folder.mkdir(exist_ok=True)
    clips.to_csv(folder / "clips.csv", index=False)
    specs, bank = np.lib.format.open_memmap(folder / "specs.npy", "w+", np.uint8, (len(clips), *old.shape[1:])), D.filters()
    specs[:len(old)] = old
    for i in range(0, len(files), 200):
        waves = [wavfile.read(ROOT / "clips" / f.split("_")[0] / f)[1] / 32768 for f in files[i:i + 200]]
        k = len(old) + i
        specs[k:k + len(waves)] = D.to_bytes(D.pictures(torch.tensor(np.stack(waves), dtype=torch.float32), bank))
    specs.flush()


def make_data():
    """One row per different recording, after the dataset's own rows."""
    d, (clips, specs, _, _) = recordings(RUN), T.load()
    d["split"] = np.where(d.safe.isin(held_out(d)), "official held out", "official")
    d = d.sort_values("split", ascending=False, kind="stable").drop_duplicates("sound")  # held-out safes come first
    clips["firmware"] = C.FACTS.firmware[clips.recording_id].values
    columns = ["recording_id", "safe_brand", "firmware", "mic", "digits_correct", "split", "safe"]
    both = pd.concat([clips, d], ignore_index=True)[columns]
    write_data(both, specs, d.file.tolist(), OUT)
    print(pd.crosstab([both.split, both.safe_brand], both.digits_correct, margins=True))


def load(folder=OUT):
    clips, specs = pd.read_csv(folder / "clips.csv"), np.load(folder / "specs.npy", mmap_mode="r")
    facts = np.stack([clips.safe_brand == b for b in "ABC"] + [clips.firmware == f for f in (1.4, 2.0)], 1)
    return clips, specs, facts.astype("float32"), clips.digits_correct.values


def parts(clips, final=False):
    """Rows of the dataset's training clips, of X to learn from, and the extra ones of A, B and C."""
    B, split = clips.safe_brand.values, clips.split.values
    run = ["official", "official held out"] if final else ["official"]
    x = np.flatnonzero((B == "X") & np.isin(split, ["X", *run]))
    return np.flatnonzero(split == "train"), x, np.flatnonzero((B != "X") & np.isin(split, run + ["validation"] * final))


def x_shift(clips, specs, known):
    B = clips.safe_brand.values
    return A.shifts(specs, B, {**{b: known[B[known] == b] for b in "ABC"}, "X": np.flatnonzero(clips.split == "X")})


def train(version, seed, threads, data, rows, out, network=T.Listener):
    """One CNN that learns from these rows, saved to out."""
    torch.set_num_threads(threads)
    clips, specs, facts, y = data
    known = np.flatnonzero(clips.split == "train")
    options = dict(A.OPTIONS, tails=C.tails(clips, specs, known), seed=seed, checkpoint=out.with_suffix(".resume"))
    if version in ("tuned", "joint"):
        options["shift"] = x_shift(clips, specs, known)
    if version == "tuned":
        base = torch.load(T.CACHE / f"align/both_X{A.tag(seed)}.pt")
        model = E.fine_tune(base, rows, known, (specs, facts, y), options)
    else:
        if version != "abc":
            options["weight"] = 1 / clips.safe_brand[rows].map(clips.safe_brand[rows].value_counts()).values
        torch.manual_seed(seed)
        model = T.fit(network(4 if version == "joint" else 2, 5), specs, facts, y, rows, A.EPOCHS, A.RATE, **options)
    torch.save(model.state_dict(), out)
    out.with_suffix(".resume").unlink()
    print("trained", version, seed, flush=True)


def fit(version, seed, threads, final=False):
    out = (OUT / "final" if final else OUT) / f"{version}_{seed}.pt"
    if not out.exists():
        data = load()
        known, x, abc = parts(data[0], final)
        train(version, seed, threads, data, x if version == "tuned" else np.r_[known, abc if version == "abc" else x], out)


def answers(paths, specs, facts, rows, shift=None, network=T.Listener):
    """Average answer of several CNNs."""
    p = []
    for path in paths:
        state = torch.load(path)
        model = network(state["see.0.weight"].shape[1], 5)
        model.load_state_dict(state)
        p.append(T.predict(model, specs, facts, rows, shift))
    return np.mean(p, 0)


def evidence(p, prior):
    """What the search makes of an answer, before its floor."""
    q = (p / prior)[:, :6]
    return np.c_[q / q.sum(1, keepdims=True), np.zeros(len(q))]


def counts(y):
    return np.bincount(y, minlength=7) / len(y)


def compare(old, new, y, unit):
    """New minus old, exact and log loss, with 95% ranges from redrawing whole units (safes, or single clips)."""
    n = np.arange(len(y))
    gain = np.c_[(new.argmax(1) == y) * 1. - (old.argmax(1) == y),
                 np.log(np.maximum(old[n, y], 1e-6)) - np.log(np.maximum(new[n, y], 1e-6))]
    sums = pd.DataFrame(gain).assign(n=1).groupby(np.asarray(unit)).sum().values
    draws = sums[np.random.default_rng(0).integers(0, len(sums), (4000, len(sums)))].sum(1)
    low, high = np.percentile(draws[:, :2] / draws[:, 2:], [2.5, 97.5], axis=0)
    out = {}
    for i, name in enumerate(("exact_gain", "loss_gain")):
        out |= {name: gain[:, i].mean(), f"{name}_low": low[i], f"{name}_high": high[i]}
    return out


def judge(kind):
    """Scores on held-out safes, and on the official clips each version trained on (heard again, not held out)."""
    clips, specs, facts, y = load()
    known, x, abc = parts(clips)
    B, split = clips.safe_brand.values, clips.split.values
    mine = (B == "X") if kind == "X" else (B != "X")
    tables = json.loads((ROOT / "weights/tables.json").read_text())
    sets = {"held-out safes": np.flatnonzero(mine & (split == "official held out") & (y < 6)),
            "trained on": np.flatnonzero(mine & (split == "official") & (y < 6))}
    if kind == "X":
        shift = x_shift(clips, specs, known)
        versions = {"current": ([ROOT / f"weights/x_{s}.pt" for s in range(3)], shift, {"X": tables["prior"]["X"]})}
        for v in ("tuned", "joint", "plain"):
            versions[v] = [OUT / f"{v}_{s}.pt" for s in range(3)], None if v == "plain" else shift, {"X": counts(y[x])}
    else:
        sets["validation"] = np.flatnonzero(split == "validation")
        sets["validation, technicians"] = sets["validation"][
            (C.FACTS.technician[clips.recording_id[sets["validation"]]] != "trainee_03").values]
        both = np.r_[known, abc]
        versions = {"current": ([T.CACHE / f"change/both_{s}.pt" for s in range(4)], None, tables["prior"]),
                    "abc": ([OUT / f"abc_{s}.pt" for s in range(4)], None,
                            {b: counts(y[both][B[both] == b]) for b in "ABC"})}
    rows, kept = [], []
    for name, i in sets.items():
        said = {}
        for v, (paths, shift_, prior) in versions.items():
            p = answers(paths, specs, facts, i, shift_)
            said[v] = p if name.startswith("validation") else evidence(p, np.stack([prior[b] for b in B[i]]))
            kept.append(pd.DataFrame(said[v], columns=[f"p{t}" for t in range(7)]).assign(
                pool=v, clips=name, brand=B[i], safe=clips.safe.values[i], label=y[i]))
        table, unit = clips.iloc[i], clips.safe.fillna(-1).values[i]
        if name.startswith("validation"):
            unit = i  # no safes here, so clips are redrawn one by one
        for by in ("all", "safe_brand", "mic", "firmware", "phone, by brand"):
            group = {"all": pd.Series("all", table.index), "phone, by brand": table.safe_brand.where(table.mic == "phone")}
            group = group[by] if by in group else table[by]
            for g in group.dropna().unique():
                k = (group == g).values
                rows += [dict(clips=name, by=by, group=g, version=v, n=k.sum(), **T.score(p[k], y[i][k]),
                              **compare(said["current"][k], p[k], y[i][k], unit[k])) for v, p in said.items()]
    res = pd.DataFrame(rows).round(4)
    res.to_csv(T.HERE / f"official_{kind}.csv", index=False)
    pd.concat(kept).to_pickle(OUT / f"answers_{kind}.pkl")
    print(res.to_string())


def final_prior():
    clips, _, _, y = load()
    known, x, abc = parts(clips, final=True)
    both, B = np.r_[known, abc], clips.safe_brand.values
    return {b: counts(y[both][B[both] == b]).tolist() for b in "ABC"} | {"X": counts(y[x]).tolist()}


def save_final(name, source, prior):
    """Lay the final CNNs out like weights/. heard_as stays: it only plans guesses, and hardly matters."""
    folder, tables = ROOT / name, json.loads((ROOT / "weights/tables.json").read_text())
    folder.mkdir(exist_ok=True)
    (folder / "tables.json").write_text(json.dumps(dict(tables, prior=prior), indent=1))
    for version, file in (("joint", "x"), ("abc", "abc")):
        for s in range(SEEDS[version]):
            shutil.copy(source / f"{version}_{s}.pt", folder / f"{file}_{s}.pt")


def play(pools, brand, seed, n):
    """Marks in n simulated safes. Every version gets the same codes and the same draws.
    pools: {version: (answers to new clips, answers to clips it had learnt, how often to draw from those)}"""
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
            # The prior is already divided out, see evidence(). The floors are those of play.py.
            search = Search(np.ones(7) / 7, table, .03 if brand == "X" else .01)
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


def simulate(kind, workers):
    """Marks per safe: with new recordings only, and if run 2 repeats run 1's recordings as run 1 repeated its own."""
    out, names = [], {"label": "true", **{f"p{t}": t for t in range(7)}}
    for b in ("X" if kind == "X" else "ABC"):
        d = pd.read_pickle(OUT / f"answers_{kind}.pkl").query("brand == @b").rename(columns=names)
        versions = list(d.pool.unique())
        for repeats in (False, True):
            share = REPEATS[b] if repeats else 0
            pools = {v: (g[g.clips == "held-out safes"], g[g.clips == "trained on"], share) for v, g in d.groupby("pool")}
            got = joblib.Parallel(workers)(joblib.delayed(play)(pools, b, s, 40) for s in range(30))
            got = pd.DataFrame(sum(got, [])).groupby("seed")[versions].mean()
            for v in versions:
                gain = got[v] - got.current
                low, high = np.percentile(gain, [2.5, 97.5])
                out.append(dict(brand=b, version=v, repeats=repeats, marks=got[v].mean(), gain=gain.mean(),
                                low=low, high=high))
    print(pd.DataFrame(out).round(2).to_string())


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "data":
        make_data()
    elif kind == "simulate":
        simulate(sys.argv[2], int(sys.argv[3]))
    elif kind == "final":
        (OUT / "final").mkdir(exist_ok=True)
        jobs = [(v, s) for v in ("joint", "abc") for s in range(SEEDS[v])]
        joblib.Parallel(int(sys.argv[2]))(joblib.delayed(fit)(*j, int(sys.argv[3]), final=True) for j in jobs)
        save_final("weights_run1", OUT / "final", final_prior())
    else:
        jobs = [(v, s) for v in (("tuned", "joint", "plain") if kind == "X" else ("abc",)) for s in range(SEEDS[v])]
        joblib.Parallel(int(sys.argv[2]))(joblib.delayed(fit)(*j, int(sys.argv[3])) for j in jobs)
        torch.set_num_threads(8)
        judge(kind)
