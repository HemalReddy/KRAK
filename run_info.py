"""Copy a run's recordings to clips/, with a table of what is known about each one.

    python run_info.py 226      writes clips/run226/ and clips/run226_info.csv (not in git)

predict.py and cnn/official.py, official2.py and official3.py read these. run226_clips.zip, run315_clips.zip and
run622_clips.zip hold the same files, so unpacking them into clips/ does the same without play_logs/.

The portal gives recordings no names, so they get the ones SUTT's client.py uses: run226_safe12_012345.wav
is guess 012345 on safe 12 of run 226. They are listed by safe, then in the order they were guessed.
Brand, firmware and mic are what the portal sent with each recording.

ticks is the true count, worked out after the run. The guess that opened a safe is its code, and a guess
makes one tick for every leading digit it shares with the code, stopping at the first wrong one. It stays
empty if the safe never opened. Only training uses this column: predict.py never reads it.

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
sys.path.insert(0, str(ROOT / "search"))
from search import shared_digits  # noqa: E402


def main():
    run = f"run{sys.argv[1]}"
    lines = (ROOT / f"play_logs/{run}.jsonl").read_text().splitlines()
    guesses = sorted((json.loads(line) for line in lines if line), key=lambda g: (g["safe"], g["used"]))
    codes = {g["safe"]: g["code"] for g in guesses if g["opened"]}
    folder = ROOT / "clips" / run
    folder.mkdir(parents=True)  # stops here if it exists, so old files can't get mixed in
    with open(ROOT / f"clips/{run}_info.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(("file", "safe_brand", "firmware", "mic", "ticks"))
        for g in guesses:
            saved = f"safe{g['safe']}_{g['code']}.wav"  # the name play.py gave it
            shutil.copy(ROOT / f"play_logs/{run}/{saved}", folder / f"{run}_{saved}")
            ticks = shared_digits(codes[g["safe"]], g["code"]) if g["safe"] in codes else ""
            out.writerow((f"{run}_{saved}", *(g["info"][k] for k in ("safe_brand", "firmware", "mic")), ticks))
    print(f"Copied {len(guesses)} recordings")


if __name__ == "__main__":
    main()
