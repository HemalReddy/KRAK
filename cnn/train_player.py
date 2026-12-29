"""Train the seven CNNs that play safes, and make the two small tables the search needs.

    python cnn/train_player.py 4 4      workers, threads each; run again to carry on after a stop

Needs baseline/features.py and cnn/data.py first. Writes to cnn/.cache/player/, laid out like weights/,
which holds the files play.py uses: copy them there to play with new ones. A fresh run on the same laptop
gave the same seven CNNs, bit for bit. Only heard_as differs: weights/ keeps official run 1's, counted with
earlier CNNs.

  abc_0 to abc_3   A, B and C: the "both" recipe from change_test.py on the training and validation clips
  x_0 to x_2       X: the same with ring pitches lined up, then tuned on X's 60 clips. Training clips only,
                   because adding the validation clips made X worse (see final.py)
  tables.json      prior: how common each count was in training, per brand
                   heard_as[t][h]: how often a clip with t ticks is heard as h; only used to plan guesses
"""
import json
import sys

import joblib
import numpy as np
import torch

import align_test as A
import change_test as C
import evaluate as E
import train as T

OUT = T.CACHE / "player"
JOBS = [("abc", s) for s in range(4)] + [("x_base", s) for s in range(3)]


def data(splits):
    """Pictures, facts, counts, rows to learn from, X's rows, and how far to slide each clip's pitches for X."""
    clips, specs, brand, y = T.load()
    B, known, few = clips.safe_brand.values, np.flatnonzero(clips.split.isin(splits)), np.flatnonzero(clips.split == "X")
    shift = A.shifts(specs, B, {**{b: known[B[known] == b] for b in "ABC"}, "X": few})
    return clips, specs, C.with_firmware(clips, brand), y, known, few, shift


def fit(name, seed, threads):
    out = OUT / f"{name}_{seed}.pt"
    if out.exists():
        return
    torch.set_num_threads(threads)
    x = name == "x_base"
    clips, specs, facts, y, known, _, shift = data(["train"] if x else ["train", "validation"])
    torch.manual_seed(seed)
    model = T.fit(T.Listener(4 if x else 2, 5), specs, facts, y, known, A.EPOCHS, A.RATE, **A.OPTIONS, seed=seed,
                  tails=C.tails(clips, specs, known), shift=shift if x else None, checkpoint=out.with_suffix(".resume"))
    torch.save(model.state_dict(), out)
    out.with_suffix(".resume").unlink()
    print("trained", name, seed, flush=True)


def finish():
    """Teach the three X CNNs from X's 60 clips, and make the tables."""
    clips, specs, facts, y, known, few, shift = data(["train"])
    B, held_out, answers = clips.safe_brand.values, np.flatnonzero(clips.split == "validation"), []
    options = dict(A.OPTIONS, tails=C.tails(clips, specs, known), shift=shift)
    for seed in range(3):
        base = torch.load(OUT / f"x_base_{seed}.pt")
        torch.save(E.fine_tune(base, few, known, (specs, facts, y), dict(options, seed=seed)).state_dict(),
                   OUT / f"x_{seed}.pt")
        model = T.Listener(4, 5)
        model.load_state_dict(base)
        answers.append(T.predict(model, specs, facts, held_out, shift))
    heard = np.mean(answers, 0).argmax(1)
    prior, heard_as = {"X": [1 / 7] * 7}, {}
    for b in "ABC":
        prior[b] = (np.bincount(y[known[B[known] == b]], minlength=7) / (B[known] == b).sum()).tolist()
        table, own = np.ones((7, 7), int), B[held_out] == b  # start at 1, so nothing is "impossible"
        np.add.at(table, (y[held_out][own], heard[own]), 1)
        heard_as[b] = table.tolist()
    # 60 clips are too few for X's own table. The other three added up scored the same in simulated safes.
    heard_as["X"] = np.sum(list(heard_as.values()), 0).tolist()
    (OUT / "tables.json").write_text(json.dumps(dict(x_shift=int(shift[few[0]]), prior=prior, heard_as=heard_as), indent=1))


if __name__ == "__main__":
    workers, threads = int(sys.argv[1]), int(sys.argv[2])
    OUT.mkdir(exist_ok=True)
    joblib.Parallel(workers)(joblib.delayed(fit)(*job, threads) for job in JOBS)
    torch.set_num_threads(threads)
    finish()
