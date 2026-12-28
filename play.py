"""Play a PRACTICE run: listen with the CNN, pick guesses with the Bayesian search.

    python play.py

Carries on with your open practice run, or starts one. Stop it whenever you like and run it
again: the portal remembers every guess and resends old recordings for free. This version
has no way to play an official run. Every guess and its recording are saved in play_logs/.

Practice X safes replay the 60 example clips, which the CNN learned X from. So an official X
safe will be harder than a practice one. In run 72, no A, B or C clip was a copy of a training clip.
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "cnn"), str(ROOT / "search")]
import data as D  # noqa: E402
import play_safes  # noqa: E402
import train as T  # noqa: E402
from client import DEFAULT_URL, KrakClient, KrakError, ask_token  # noqa: E402
from search import MAX_GUESSES, Search, shared_digits  # noqa: E402

play_safes.simulate.HERE = T.CACHE / "both"  # how the averaged CNNs mishear, from average_test.py
GAP = .14  # seconds to wait before each guess; the portal allows 8 a second
FLOOR = {"A": .01, "B": .01, "C": .01, "X": .03}  # chosen in the simulator, on tuning clips
CAVEAT = "Practice X safes use clips the CNN has already learned, so an official run will be harder."


class Ears:
    def __init__(self):
        # Several CNNs hear every clip, and their answers are averaged: four for A, B and C, three for X.
        self.models = [T.Listener(facts=5) for _ in range(4)]
        for s, m in enumerate(self.models):
            m.load_state_dict(torch.load(T.CACHE / f"change/both_{s}.pt"))
        x = torch.load(T.CACHE / "x_average.pt")  # these line up ring pitches, which suits X
        self.x_models, self.x_shift, self.x_channel = [T.Listener(4) for _ in x["models"]], np.array([x["shift"]]), x["channel"].numpy()
        for m, state in zip(self.x_models, x["models"]):
            m.load_state_dict(state)
        self.bank = D.filters()

    def hear(self, wav, info):
        """Probability of 0 to 6 ticks. info: what the portal says about the recording."""
        rate, a = wavfile.read(io.BytesIO(wav))
        if rate != D.FS or a.shape != (20000,) or a.dtype != np.int16:
            raise SystemExit(f"Unexpected recording: {rate} Hz, {a.shape}, {a.dtype}. The CNN needs 1.25 s at 16 kHz.")
        x = D.to_bytes(D.pictures(torch.tensor(a[None] / 32768, dtype=torch.float32), self.bank))
        facts = [info["safe_brand"] == b for b in "ABC"] + [str(info.get("firmware")) == f for f in ("1.4", "2.0")]
        facts, one = np.array([facts], "float32"), np.arange(1)
        if facts[0, :3].any():
            return np.mean([T.predict(m, x, facts, one)[0] for m in self.models], 0)
        return np.mean([T.predict(m, x, facts[:, :3], one, self.x_shift)[0] for m in self.x_models], 0)


class Log:
    """One JSON line per guess. A line cut short by a crash is skipped; the guess is fetched again."""

    def __init__(self, path):
        self.path, self.rows, self.clips = path, {}, path.with_suffix("")
        self.clips.mkdir(parents=True, exist_ok=True)
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.rows[r["safe"], r["code"]] = r
                except ValueError:
                    pass

    def add(self, **row):
        if (row["safe"], row["code"]) not in self.rows:
            self.rows[row["safe"], row["code"]] = row
            with open(self.path, "a") as f:
                f.write("\n" + json.dumps(row))  # newline first, in case the last line was cut short


def accuracy(log, safe, code):
    """(exact, within one, clips): what the CNN heard against the truth, once the code is known."""
    miss = [abs(np.argmax(r["p"]) - shared_digits(code, c)) for (s, c), r in log.rows.items() if s == safe and c != code]
    return sum(m == 0 for m in miss), sum(m <= 1 for m in miss), len(miss)


def play_safe(run, safe, ears, log, sim):
    """Returns the code if the safe opens, else None."""
    n, search, old = safe["safe_no"], None, list(dict.fromkeys(safe["guesses"]))
    left = safe["attempts_left"]
    if safe["attempts_used"] + left != MAX_GUESSES or len(old) != safe["attempts_used"]:
        raise SystemExit(f"Safe {n} doesn't add up to {MAX_GUESSES} guesses, so the search would plan wrongly. Stopping.")
    while old or left:
        # Old guesses go first, in order, to rebuild what the search knew. They cost nothing.
        # The very first guess is free choice: every code is equally likely.
        code = old.pop(0) if old else search.next_guess() if search else "012345"
        time.sleep(GAP)
        r = run.guess(n, code)
        brand, left = r.clip_info["safe_brand"], r.attempts_left
        (log.clips / f"safe{n}_{code}.wav").write_bytes(r.wav)
        p = ears.hear(r.wav, r.clip_info)
        log.add(safe=n, code=code, used=r.attempts_used, opened=r.opened, info=r.clip_info, p=np.round(p, 5).tolist())
        if r.opened:
            print(f"\nSafe {n}: opened on guess {r.attempts_used}", end="")
            return code
        if search is None:
            b = brand if brand in FLOOR else "X"
            search = Search(sim["prior"][b], ears.x_channel if b == "X" else sim[f"both:{b}", "channel"], FLOOR[b])
        search.update(code, p)
        print(f"\rSafe {n} ({brand}): {search.used} guesses, likeliest code {search.codes.max():.0%} sure   ", end="", flush=True)
    return None


def play(client, ears, folder):
    run = client.start_run("practice")  # carries on with an open one if there is one
    if run.kind != "practice":
        raise SystemExit("This is not a practice run. Stopping without guessing.")
    log, sim = Log(folder / f"run{run.id}.jsonl"), play_safes.simulate.load()
    print(f"Practice run {run.id}: {run.n_safes} safes. {CAVEAT}")
    total = np.zeros(3, int)
    for safe in run.safes:
        n, code = safe["safe_no"], None
        if safe["state"] == "active":
            code = play_safe(run, safe, ears, log, sim)
        elif safe["state"] == "opened":
            code = safe["guesses"][-1]  # opened earlier
        if not code:
            print(f"\nSafe {n}: not opened")
            continue
        exact, near, clips = accuracy(log, n, code)
        total += exact, near, clips
        print(f"\nSafe {n}: code {code}. The CNN was exactly right on {exact} of the {clips} clips before that, within one on {near}")
    run.resume()
    print(f"Opened {sum(s['state'] == 'opened' for s in run.safes)} of {run.n_safes}. Run is {run.state}, score {run.score}.")
    if total[2]:
        print(f"CNN on opened safes: {total[0] / total[2]:.0%} exact, {total[1] / total[2]:.0%} within one. {CAVEAT}")
    return run


if __name__ == "__main__":
    ears = Ears()  # load the model first, so a missing file shows up before the token prompt
    try:
        play(KrakClient(DEFAULT_URL, ask_token().strip()), ears, ROOT / "play_logs")
    except KrakError as e:
        raise SystemExit(f"\nThe portal said: {e}")
    except OSError as e:
        raise SystemExit(f"\nConnection trouble: {e}\nNothing is lost. Run python play.py again to carry on.")
