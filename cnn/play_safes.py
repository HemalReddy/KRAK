"""Run the safe simulator from search/ with the CNN's held-out probabilities.

    python cnn/play_safes.py       needs .cache/clip_probs.joblib from evaluate.py; writes sim_results.csv
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "search"))
import simulate  # noqa: E402

# Set outside the main block on purpose: each worker process re-reads this file, and needs it too.
simulate.HERE = HERE / ".cache"

if __name__ == "__main__":
    simulate.main()
    shutil.copy(HERE / ".cache/sim_results.csv", HERE / "sim_results.csv")
