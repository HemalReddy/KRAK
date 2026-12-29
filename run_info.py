"""Copy a run's recordings for predict.py, and list each one's brand and firmware as the portal sent them.

    python run_info.py 226      writes clips/run226/ and clips/run226_info.csv (not in git)

The portal gives recordings no names, so they get the ones SUTT's client.py uses: run226_safe12_012345.wav
is guess 012345 on safe 12 of run 226. They are listed by safe, then in the order they were guessed.
How a guess did is not used or written.

predictions.csv covers all 7,960 recordings of official run 1 (run 226). That is an assumption: there is
no separate test set, and SUTT hasn't confirmed that these are the clips it wants. It was made with
    python predict.py clips/run226 clips/run226_info.csv
"""
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    run = f"run{sys.argv[1]}"
    lines = (ROOT / f"play_logs/{run}.jsonl").read_text().splitlines()
    guesses = sorted((json.loads(line) for line in lines if line), key=lambda g: (g["safe"], g["used"]))
    folder = ROOT / "clips" / run
    folder.mkdir(parents=True)  # stops here if it exists, so old files can't get mixed in
    with open(ROOT / f"clips/{run}_info.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(("file", "safe_brand", "firmware"))
        for g in guesses:
            saved = f"safe{g['safe']}_{g['code']}.wav"  # the name play.py gave it
            shutil.copy(ROOT / f"play_logs/{run}/{saved}", folder / f"{run}_{saved}")
            out.writerow((f"{run}_{saved}", g["info"]["safe_brand"], g["info"]["firmware"]))
    print(f"Copied {len(guesses)} recordings")


if __name__ == "__main__":
    main()
