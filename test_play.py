"""Test play.py offline against a pretend portal, with a crash and a resume.

    python test_play.py

The pretend portal answers with validation clips, which the CNN never trained on. The X safe is
only there to check that X works: its clips are the 60 the CNN learnt X from.
"""
import base64
import tempfile
import time
from pathlib import Path

import numpy as np

import play
from change_test import FACTS
from client import KrakClient  # SUTT's file, needed next to this one
from search import shared_digits

BRANDS = "ABCXB"


class Portal(KrakClient):
    """Uses the real client's Run class; only the network is replaced."""

    def __init__(self, crash_after):
        clips = play.T.load()[0].query("split != 'train'")
        clips["firmware"] = FACTS.firmware[clips.recording_id].astype(str).values
        self.clips = {k: g[["folder", "recording_id", "firmware"]].values for k, g in clips.groupby(["safe_brand", "digits_correct"])}
        self.rng, self.crash_after, self.times, self.sent, self.firmware = np.random.default_rng(1), crash_after, [], {}, {}
        self.codes = [f"{self.rng.integers(10 ** 6):06d}" for _ in BRANDS]
        self.safes = [dict(safe_no=i + 1, attempts_used=0, attempts_left=80, state="active", guesses=[]) for i in range(len(BRANDS))]
        for i in range(len(BRANDS)):  # like the real run: a few random guesses made before play.py existed
            for _ in range(6):
                self.answer(i, f"{self.rng.integers(10 ** 6):06d}")

    def answer(self, i, code):
        s, brand = self.safes[i], BRANDS[i]
        if code not in s["guesses"]:
            assert s["state"] == "active" and s["attempts_left"] > 0
            s["guesses"].append(code)
            s["attempts_used"] += 1
            s["attempts_left"] -= 1
            ticks = shared_digits(self.codes[i], code)
            s["state"] = "opened" if ticks == 6 else "active" if s["attempts_left"] else "spent"
            folder, rid, firmware = self.rng.choice(self.clips[brand, ticks])
            self.firmware[i, code] = firmware
            self.sent[i, code] = (play.ROOT / "krak_dataset" / folder / "recordings" / f"{rid}.wav").read_bytes()
        return dict(opened=code == self.codes[i], attempts_used=s["attempts_used"], attempts_left=s["attempts_left"],
                    audio_wav_b64=base64.b64encode(self.sent[i, code]).decode(), clip_info=dict(safe_brand=brand, firmware=self.firmware[i, code]))

    def _request(self, method, path, body=None, retry=True):
        assert "official" not in str(body)
        if path == "/runs" and method == "GET":
            return dict(runs=[dict(id=1, kind="practice", state="active")])
        if path.endswith("/guess"):
            self.times.append(time.monotonic())
            data = self.answer(int(path.split("/")[4]) - 1, body["guess"])
            if len(self.times) == self.crash_after:  # the guess counted, but the reply never arrived
                raise OSError("pretend crash")
            return data
        over = all(s["state"] != "active" for s in self.safes)
        return dict(id=1, kind="practice", n_safes=len(BRANDS), score=None, state="finished" if over else "active",
                    safes=[dict(s, guesses=list(s["guesses"])) for s in self.safes])


if __name__ == "__main__":
    ears = play.Ears()
    used = {}  # which CNN hears which brand
    for name, model in [*enumerate(ears.models), *((f"X{k}", m) for k, m in enumerate(ears.x_models))]:
        model.register_forward_hook(lambda *_, n=name: used.setdefault(hearing, set()).add(n))
    hear = ears.hear

    def watched(wav, info):
        global hearing
        hearing = info["safe_brand"]
        return hear(wav, info)
    ears.hear = watched
    with tempfile.TemporaryDirectory() as tmp:
        portal, folder = Portal(crash_after=60), Path(tmp)
        try:
            play.play(portal, ears, folder)
            raise AssertionError("the pretend crash didn't happen")
        except OSError as e:
            print(f"\n--- {e}; starting again ---")
        with open(folder / "run1.jsonl", "a") as f:
            f.write('\n{"safe": 1, "co')  # a line cut short
        before = [list(s["guesses"]) for s in portal.safes]
        run = play.play(portal, ears, folder)
        assert run.state == "finished"
        assert all(s["guesses"][:len(b)] == b for s, b in zip(portal.safes, before))
        log = play.Log(folder / "run1.jsonl").rows
        # Every guess is in the log exactly once, the one lost in the crash included.
        assert set(log) == {(s["safe_no"], c) for s in portal.safes for c in s["guesses"]}
        assert len((folder / "run1.jsonl").read_text().split("\n")) == len(log) + 2  # blank first line, cut line
        assert np.diff(portal.times).min() >= 1 / 8
        for (i, code), wav in portal.sent.items():
            assert (folder / f"run1/safe{i + 1}_{code}.wav").read_bytes() == wav
        assert used == {"A": {0, 1, 2, 3}, "B": {0, 1, 2, 3}, "C": {0, 1, 2, 3}, "X": {"X0", "X1", "X2"}}
    print("All checks passed.")
