"""Play a run: listen with the CNN, pick guesses with the Bayesian search.

    python play.py                 practice
    python play.py --official      uses up one of your 3 official runs, after you type a confirmation

Carries on with your open run of that kind, or starts one. Stop it whenever you like and run the
same command again: the portal remembers every guess and resends old recordings for free. If the
connection drops, it waits and tries again. Every guess and its recording are saved in play_logs/.

Practice X safes replay the 60 example clips, which the CNN learned X from. So an official X
safe will be harder than a practice one. In run 72, no A, B or C clip was a copy of a training clip.
"""
import argparse
import ctypes
import http.client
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
from search import MAX_GUESSES, Search, marks, shared_digits  # noqa: E402

play_safes.simulate.HERE = T.CACHE / "both"  # how the averaged CNNs mishear, from average_test.py
MODELS = "final"  # which CNNs hear A, B and C: "final" (trained on the validation clips too, see cnn/final.py) or "current"
FILES = dict(current=("change/both", "x_both.pt"), final=("final/abc", "x_both.pt"))  # X keeps its models: final/x.pt did worse
OFFICIAL_RUNS = 3  # the competition gives everyone this many
WAIT = 30  # seconds between tries when the portal can't be reached, after the client's own six tries
GAP = .14  # seconds to wait before each guess; the portal allows 8 a second
FLOOR = {"A": .01, "B": .01, "C": .01, "X": .03}  # chosen in the simulator, on tuning clips
CAVEAT = "Practice X safes use clips the CNN has already learned, so an official run will be harder."


class Ears:
    def __init__(self):
        # Several CNNs hear every clip, and their answers are averaged: four for A, B and C, three for X.
        known, x = FILES[MODELS]
        self.models = [T.Listener(facts=5) for _ in range(4)]
        for s, m in enumerate(self.models):
            m.load_state_dict(torch.load(T.CACHE / f"{known}_{s}.pt"))
        x = torch.load(T.CACHE / x)  # these line up ring pitches, which suits X
        self.x_models, self.x_shift, self.x_channel = [T.Listener(4, 5) for _ in x["models"]], np.array([x["shift"]]), x["channel"].numpy()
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
        return np.mean([T.predict(m, x, facts, one, self.x_shift)[0] for m in self.x_models], 0)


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


def patiently(ask, *args):
    """Keep asking until the portal answers. Only for things that are safe to ask twice."""
    while True:
        try:
            return ask(*args)
        except KrakError as e:
            if e.status < 500 and e.status != 429 and e.code not in ("paused", "not_ready"):
                raise
            trouble = e
        except (OSError, http.client.HTTPException, ValueError) as e:  # ValueError: a garbled reply
            trouble = e
        print(f"\n{time.strftime('%H:%M:%S')} {trouble}. Trying again in {WAIT} s (Ctrl+C stops, and nothing is lost)", flush=True)
        time.sleep(WAIT)


def open_run(client, kind):
    """The run of this kind that is still open, or None. Never starts one. Also how many were ever started."""
    runs = [r for r in patiently(client.list_runs) if r["kind"] == kind]
    active = [r["id"] for r in runs if r["state"] == "active"]
    return patiently(client.get_run, active[0]) if active else None, len(runs)


def official_run(client, ask=input):
    """The open official run, or a new one if the player types the confirmation."""
    run, used = open_run(client, "official")
    if run:
        print(f"Carrying on with official run {run.id}. This doesn't use up another one.")
        return run
    print(f"You have used {used} of your {OFFICIAL_RUNS} official runs, so {OFFICIAL_RUNS - used} left.")
    if used >= OFFICIAL_RUNS:
        raise SystemExit("There is no official run left to start.")
    phrase = f"start official run {used + 1}"
    print(f"Starting one uses it up for good, even if you stop halfway. To start, type: {phrase}")
    if ask("> ").strip() != phrase:
        raise SystemExit("That doesn't match, so nothing was started.")
    try:
        return client.start_run("official")
    except (OSError, http.client.HTTPException, ValueError, KrakError) as e:
        if isinstance(e, KrakError) and e.status < 500:
            raise
        print(f"The reply got lost ({e}). Checking whether the run started.")
    for _ in range(10):  # never send the start twice: look for the run instead
        time.sleep(WAIT)
        run, _ = open_run(client, "official")
        if run:
            return run
    raise SystemExit("No run seems to have started. Check your dashboard before you try again.")


def accuracy(log, safe, code):
    """(exact, within one, clips): what the CNN heard against the truth, once the code is known."""
    miss = [abs(np.argmax(r["p"]) - shared_digits(code, c)) for (s, c), r in log.rows.items() if s == safe and c != code]
    return sum(m == 0 for m in miss), sum(m <= 1 for m in miss), len(miss)


def play_safe(run, safe, ears, log, sim):
    """Returns (code or None, guesses used, marks). Marks for a safe that stays shut are the CNN's estimate."""
    n, search, old = safe["safe_no"], None, list(dict.fromkeys(safe["guesses"]))
    left = safe["attempts_left"]
    if safe["attempts_used"] + left != MAX_GUESSES or len(old) != safe["attempts_used"]:
        raise SystemExit(f"Safe {n} doesn't add up to {MAX_GUESSES} guesses, so the search would plan wrongly. Stopping.")
    p = np.eye(7)[0]
    while old or left:
        # Old guesses go first, in order, to rebuild what the search knew. They cost nothing.
        # The very first guess is free choice: every code is equally likely.
        new = not old
        code = old.pop(0) if old else search.next_guess() if search else "012345"
        time.sleep(GAP)
        try:
            r = patiently(run.guess, n, code)
        except KrakError as e:
            if e.code not in ("safe_opened", "attempts_spent", "run_finished"):
                raise
            # The guess before a lost reply can be the one that ended this safe.
            patiently(run.resume)
            now = run.safes[n - 1]
            if now["state"] == "active":
                raise
            opened = now["state"] == "opened"
            return code if opened else None, now["attempts_used"], marks(opened, now["attempts_used"], p @ np.arange(7))
        if new and r.attempts_used != (search.used if search else 0) + 1:
            raise SystemExit(f"\nSafe {n} has more guesses than this program made. Is another copy running? Stopping.")
        brand, left = r.clip_info["safe_brand"], r.attempts_left
        (log.clips / f"safe{n}_{code}.wav").write_bytes(r.wav)
        p = ears.hear(r.wav, r.clip_info)
        log.add(safe=n, code=code, used=r.attempts_used, opened=r.opened, info=r.clip_info, p=np.round(p, 5).tolist())
        if r.opened:
            return code, r.attempts_used, marks(True, r.attempts_used, 6)
        if search is None:
            b = brand if brand in FLOOR else "X"
            search = Search(sim["prior"][b], ears.x_channel if b == "X" else sim[f"both:{b}", "channel"], FLOOR[b])
        search.update(code, p)
        print(f"\rSafe {n} ({brand}): {search.used} guesses, likeliest code {search.codes.max():.0%} sure   ", end="", flush=True)
    return None, MAX_GUESSES, marks(False, MAX_GUESSES, p @ np.arange(7))


def play(client, ears, folder, kind="practice", ask=input):
    run = official_run(client, ask) if kind == "official" else patiently(client.start_run, "practice")
    if run.kind != kind:
        raise SystemExit(f"This is not a run of the {kind} kind. Stopping without guessing.")
    caveat = CAVEAT if kind == "practice" else ""
    log, sim = Log(folder / f"run{run.id}.jsonl"), play_safes.simulate.load()
    print(f"{kind.capitalize()} run {run.id}: {run.n_safes} safes, heard by the {MODELS} CNNs. {caveat}")
    total, score = np.zeros(3, int), []
    for safe in run.safes:
        n = safe["safe_no"]
        if safe["state"] == "active":
            code, used, points = play_safe(run, safe, ears, log, sim)
        else:  # finished before a restart
            last, used = safe["guesses"][-1], safe["attempts_used"]
            code = last if safe["state"] == "opened" else None
            points = marks(bool(code), used, log.rows.get((n, last), {"p": np.eye(7)[0]})["p"] @ np.arange(7))
        score.append(points)
        print(f"\nSafe {n} of {run.n_safes}: {f'code {code} on guess {used}' if code else 'not opened'}. Score so far about {np.mean(score):.1f}", end="")
        if code:
            exact, near, clips = accuracy(log, n, code)
            total += exact, near, clips
            print(f". The CNN was exactly right on {exact} of the {clips} clips before that, within one on {near}")
    patiently(run.resume)
    (folder / f"run{run.id}_result.json").write_text(json.dumps(dict(kind=run.kind, state=run.state, score=run.score, safes=run.safes)))
    print(f"\nOpened {sum(s['state'] == 'opened' for s in run.safes)} of {run.n_safes}. Run is {run.state}, score {run.score}.")
    if total[2]:
        print(f"CNN on opened safes: {total[0] / total[2]:.0%} exact, {total[1] / total[2]:.0%} within one. {caveat}")
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", action="store_true", help="play an official run; asks you to confirm before starting one")
    kind = "official" if parser.parse_args().official else "practice"
    ears = Ears()  # load the model first, so a missing file shows up before the token prompt
    if sys.platform == "win32":  # ask Windows not to fall asleep until this program ends; closing the lid still does it
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        play(KrakClient(DEFAULT_URL, ask_token().strip()), ears, ROOT / "play_logs", kind)
    except KrakError as e:
        raise SystemExit(f"\nThe portal said: {e}")
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Nothing is lost: run the same command again to carry on.")
