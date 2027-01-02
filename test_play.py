"""Test play.py offline against a pretend portal that loses replies, drops out and crashes the program.

    python test_play.py          5 practice safes at real speed
    python test_play.py 200      an official run of 200 safes, without the waiting
    python test_play.py 200 weights_run1      the same with those models

This tests the program, so ignore the score: the pretend portal answers with validation clips and
X's 60 clips, and the final CNNs have trained on both.
"""
import base64
import functools
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import play
import train as T
from change_test import FACTS
from client import KrakClient, KrakError  # SUTT's file, needed next to this one
from search import marks, shared_digits


class Crash(Exception):
    """The program dies."""


class Portal(KrakClient):
    """Uses the real client's Run class; only the network is replaced.

    faults: guess number -> what goes wrong there.
      "crash before"  dies before the guess is sent      "crash after"  dies before the reply is logged
      "lost"          guess counted, reply lost          "down"         no connection for five tries
    Guesses are numbered across restarts. "between" crashes on the first guess of a new safe.
    """

    def __init__(self, brands, faults, official=(), strict=False):
        clips = T.load()[0].query("split != 'train'")
        clips["firmware"] = FACTS.firmware[clips.recording_id].astype(str).values
        self.clips = {k: g[["folder", "recording_id", "firmware"]].values
                      for k, g in clips.groupby(["safe_brand", "digits_correct"])}
        self.rng, self.brands, self.faults, self.strict = np.random.default_rng(1), brands, dict(faults), strict
        self.times, self.sent, self.firmware, self.down, self.starts, self.lose_start = [], {}, {}, 0, [], False
        self.codes = [f"{self.rng.integers(10 ** 6):06d}" for _ in brands]
        self.safes = [dict(safe_no=i + 1, attempts_used=0, attempts_left=80, state="active", guesses=[])
                      for i in range(len(brands))]
        self.runs = [dict(id=9 + k, kind="official", state=s) for k, s in enumerate(official)]  # newest first

    def answer(self, i, code):
        s, brand = self.safes[i], self.brands[i]
        if code not in s["guesses"] or self.strict and s["state"] != "active":
            if s["state"] != "active":  # strict: even a repeat is refused once the safe is done
                raise KrakError(409, "safe_opened" if s["state"] == "opened" else "attempts_spent", "This safe is done")
            s["guesses"].append(code)
            s["attempts_used"] += 1
            s["attempts_left"] -= 1
            ticks = shared_digits(self.codes[i], code)
            s["state"] = "opened" if ticks == 6 else "active" if s["attempts_left"] else "spent"
            folder, rid, firmware = self.rng.choice(self.clips[brand, ticks])
            self.firmware[i, code] = firmware
            self.sent[i, code] = (play.ROOT / "krak_dataset" / folder / "recordings" / f"{rid}.wav").read_bytes()
        return dict(opened=code == self.codes[i], attempts_used=s["attempts_used"], attempts_left=s["attempts_left"],
                    audio_wav_b64=base64.b64encode(self.sent[i, code]).decode(),
                    clip_info=dict(safe_brand=brand, firmware=self.firmware[i, code]))

    def guess(self, i, code):
        if self.down:
            self.down -= 1
            raise OSError("pretend outage")
        self.times.append(time.monotonic())
        fault = self.faults.pop(len(self.times), None)
        if not self.safes[i]["guesses"] and i and i % 60 == 0 and self.faults.pop(f"between {i}", None):
            fault = "crash before"
        if fault == "crash before":
            raise Crash
        if fault == "down":
            self.down = 4
            raise OSError("pretend outage")
        data = self.answer(i, code)
        if fault == "crash after":
            raise Crash
        if fault == "lost" or data["opened"] and self.faults.pop(f"lost opening {i}", None):
            raise OSError("pretend lost reply")
        return data

    def _request(self, method, path, body=None, retry=True):
        assert "finish" not in path
        if path == "/runs" and method == "GET":
            return dict(runs=list(self.runs))
        if path == "/runs":
            self.starts.append(body["kind"])
            self.runs.insert(0, dict(id=100 + len(self.starts), kind=body["kind"], state="active"))
            if self.lose_start:
                raise OSError("pretend lost reply")
        if path.endswith("/guess"):
            return self.guess(int(path.split("/")[4]) - 1, body["guess"])
        over = all(s["state"] != "active" for s in self.safes)
        last = [shared_digits(c, s["guesses"][-1]) if s["guesses"] else 0 for c, s in zip(self.codes, self.safes)]
        score = np.mean([marks(s["state"] == "opened", s["attempts_used"], t)
                         for s, t in zip(self.safes, last)]) if over else None
        return dict(self.runs[0], n_safes=len(self.safes), score=score, state="finished" if over else "active",
                    safes=[dict(s, guesses=list(s["guesses"])) for s in self.safes])


def check_starting():
    """An official run starts only with the typed confirmation, once, and never while one is open."""
    def start(official, typed, lose=False):
        portal = Portal("A", {}, official)
        portal.lose_start = lose
        try:
            run = play.official_run(portal, lambda _: typed)
        except SystemExit:
            run = None
        return portal.starts, run and run.id
    assert start([], "yes") == ([], None)
    assert start([], "") == ([], None)
    assert start([], "start official run 2") == ([], None)
    assert start([], "start official run 1") == (["official"], 101)
    assert start(["finished"], "start official run 2") == (["official"], 101)
    assert start(["finished"] * 3, "start official run 3") == ([], None)
    assert start(["finished"] * 3, "start official run 4") == (["official"], 101)
    assert start(["finished"] * 4, "start official run 5") == ([], None)  # none left
    assert start(["active", "finished"], "") == ([], 9)  # already open: carries on without asking
    assert start([], "start official run 1", lose=True) == (["official"], 101)  # reply lost: found, not started twice


def check_run(portal, ears, folder, kind):
    """Play to the end, starting again after every crash, then compare the log with what the portal saw."""
    crashes, typed, models = 0, iter(["start official run 1"]), ears.name  # a second confirmation would fail
    while True:
        before = [list(s["guesses"]) for s in portal.safes]
        try:
            run = play.play(portal, ears, folder, kind, lambda _: next(typed))
            break
        except Crash:
            crashes += 1
            print(f"\n--- crash {crashes}; starting again ---")
            with open(folder / "run101.jsonl", "a") as f:
                f.write('\n{"safe": 1, "co')  # a line cut short
            asked, ears.name = len(portal.times), "other models"
            try:
                play.play(portal, ears, folder, kind)
                raise AssertionError("carried on with other models")
            except SystemExit as e:
                assert f"add: --models {models}" in str(e) and len(portal.times) == asked, e
            ears.name = models
    assert portal.starts == [kind] and run.state == "finished" and not portal.faults, portal.faults
    assert all(s["guesses"][:len(b)] == b for s, b in zip(portal.safes, before))
    assert all(len(set(s["guesses"])) == len(s["guesses"]) <= 80 for s in portal.safes)
    log = play.Log(folder / "run101.jsonl").rows
    asked = {(s["safe_no"], c) for s in portal.safes for c in s["guesses"]}
    # In the log exactly once, lost and crashed ones included. A strict portal won't resend the opening guess.
    assert set(log) <= asked and asked - set(log) <= {(s["safe_no"], s["guesses"][-1]) for s in portal.safes
                                                      if portal.strict}
    assert len((folder / "run101.jsonl").read_text().split("\n")) == len(log) + 1 + crashes
    for safe, code in log:
        assert (folder / f"run101/safe{safe}_{code}.wav").read_bytes() == portal.sent[safe - 1, code]
    return crashes, len(asked)


if __name__ == "__main__":
    big = len(sys.argv) > 1
    ears, hearing = play.Ears(*sys.argv[2:3]), None
    used = {}  # which CNN hears which brand
    for name, model in [*enumerate(ears.models), *((f"X{k}", m) for k, m in enumerate(ears.x_models))]:
        model.register_forward_hook(lambda *_, n=name: used.setdefault(hearing, set()).add(n))
    hear = ears.hear

    @functools.cache
    def remembered(wav, brand, firmware):
        global hearing
        hearing = brand
        return hear(wav, dict(safe_brand=brand, firmware=firmware))
    ears.hear = lambda wav, info: remembered(wav, info["safe_brand"], info["firmware"])
    play.WAIT = 0 if big else play.GAP
    check_starting()
    with tempfile.TemporaryDirectory() as tmp:
        if big:
            n, play.GAP = int(sys.argv[1]), 0
            brands = ("XAXBXC" * n)[:n]  # half X, as in search/simulate.py
            faults = {50: "crash after", 51: "crash after", 400: "lost", 700: "crash before", 1200: "down",
                      2500: "crash after", 3000: "lost",
                      **{f"between {i}": 1 for i in (60, 120)}, **{f"lost opening {i}": 1 for i in (5, 77)}}
            portal = Portal(brands, faults, strict=True)
        else:
            portal = Portal("ABCXB", {40: "crash after", 60: "lost", 70: "down"})
        t0 = time.time()
        crashes, guesses = check_run(portal, ears, Path(tmp), "official" if big else "practice")
        print(f"{crashes} crashes survived. {guesses} guesses in {(time.time() - t0) / 60:.1f} minutes")
        if not big:
            assert np.diff(portal.times).min() >= 1 / 8
        assert used == {"X": {"X0", "X1", "X2"}, **{b: {0, 1, 2, 3} for b in "ABC"}}
    print("All checks passed.")
