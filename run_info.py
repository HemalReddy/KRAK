"""List a run's recordings for predict.py: file name, and the brand and firmware the portal sent.

    python run_info.py 226      writes play_logs/run226_info.csv for the recordings in play_logs/run226/

play.py names a recording after its safe and guess (safe12_012345.wav), because the portal gives it no
name of its own. How the guess did is not used or written.

predictions.csv covers all 7,960 recordings of official run 1 (run 226). That is an assumption: there is
no separate test set, and SUTT hasn't confirmed that these are the clips it wants. It was made with
    python predict.py play_logs/run226 play_logs/run226_info.csv
"""
import csv
import json
import sys
from pathlib import Path

LOGS = Path(__file__).resolve().parent / "play_logs"


def main():
    name = f"run{sys.argv[1]}"
    guesses = [json.loads(line) for line in (LOGS / f"{name}.jsonl").read_text().splitlines() if line]
    with open(LOGS / f"{name}_info.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(("file", "safe_brand", "firmware"))
        out.writerows((f"safe{g['safe']}_{g['code']}.wav", g["info"]["safe_brand"], g["info"]["firmware"]) for g in guesses)
    print(f"Listed {len(guesses)} recordings")


if __name__ == "__main__":
    main()
