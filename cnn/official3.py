"""The CNNs of official run 3 (weights_run2/), trained again with the recordings of run 3 added.

    python cnn/official3.py data       adds run 3's new recordings to those in official2.py's table
    python cnn/official3.py final 4 4  train on everything, for play.py --models weights_run3; workers, threads each

Only the extra recordings are new, as in official2.py, and that gave a tie on recordings the CNNs had not learnt.
So what run 3 adds should again be mostly knowing recordings that come up again. No clips are held out, so
nothing here can measure these CNNs: that takes another run.

Before this, run 3's new recordings tested other ideas, because weights_run2/ had not learnt them. None was
clearly better. The biggest was a network that counts ticks moment by moment: 77.9% exact against 82.3%
(official3_count.csv; its code is in commit f1cfc79).

Needs official2.py data first, and the clips and true counts of run 3 in clips/ (see official.py).
"""
import sys

import joblib
import pandas as pd

import official as O
import official2 as O2
import train as T

OUT = T.CACHE / "official3"


def make_data():
    """official2.py's rows, then the recordings that only run 3 had."""
    old, pictures, _, _ = O.load(O2.OUT)
    d = O.recordings(622)
    d = d[~d.sound.isin([*O.recordings(226).sound, *O.recordings(315).sound])].drop_duplicates("sound")
    d = d.assign(recording_id="run3_" + d.recording_id, split="run 3")
    both = pd.concat([old, d], ignore_index=True)[old.columns]
    O.write_data(both, pictures, d.file.tolist(), OUT)
    print(both.groupby(["split", "safe_brand"]).size().unstack())


def fit(version, seed, threads):
    out = OUT / f"final/{version}_{seed}.pt"
    if not out.exists():
        data = O.load(OUT)
        O.train(version, seed, threads, data, O2.rows_for(version, data[0], True), out)


if __name__ == "__main__":
    if sys.argv[1] == "data":
        make_data()
    else:
        (OUT / "final").mkdir(exist_ok=True)
        jobs = [(v, s) for v in ("joint", "abc") for s in range(O.SEEDS[v])]
        joblib.Parallel(int(sys.argv[2]))(joblib.delayed(fit)(*j, int(sys.argv[3])) for j in jobs)
        clips, _, _, y = O.load(OUT)
        O.save_final("weights_run3", OUT / "final", O2.priors(clips, y, True))
