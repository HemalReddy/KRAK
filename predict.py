"""Count the ticks in a folder of test clips, for the Round 1 guide's predictions.csv.

    python predict.py FOLDER info.csv      writes predictions.csv (file,ticks) in the current folder

FOLDER holds the test clips and nothing else. info.csv has one line per clip, because the CNNs listen
differently to each brand:
  file         name of the WAV, exactly as in FOLDER
  safe_brand   A, B, C or X
  firmware     1.4 or 2.0; leave it empty if it isn't known, which costs a little accuracy
Clips must be like the dataset's: 1.25 s, 16 kHz, 16 bit, one channel. Any problem stops the script, and
then no predictions.csv is written.
"""
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "cnn"))
from ears import Ears  # noqa: E402


def read_info(path):
    """info.csv as {file: its line}."""
    with open(path, newline="", encoding="utf-8-sig") as f:  # -sig: Excel puts a hidden mark at the start
        lines = list(csv.DictReader(f))
    info = {}
    for line in lines:
        name = line.get("file")
        if not name or name in info:
            raise SystemExit(f"info.csv: file is missing or listed twice: {name}")
        if line.get("safe_brand") not in ("A", "B", "C", "X") or line.get("firmware") not in (None, "", "1.4", "2.0"):
            raise SystemExit(f"info.csv: {name} needs safe_brand A, B, C or X, and firmware 1.4, 2.0 or empty")
        info[name] = line
    return info


def check_clips(folder, info):
    """The folder and info.csv must list the same files, and none may be a labelled clip of the dataset."""
    names = {p.name for p in folder.iterdir()}
    if not names or names != set(info):
        raise SystemExit(f"{len(names)} files in the folder, {len(info)} in info.csv. Only in the folder: "
                         f"{sorted(names - set(info))[:5]}. Only in info.csv: {sorted(set(info) - names)[:5]}")
    # Compare the contents, because a copied clip could have a new name.
    labelled = {hashlib.sha256(p.read_bytes()).digest() for p in ROOT.glob("krak_dataset/*/recordings/*.wav")}
    known = [n for n in sorted(names) if hashlib.sha256((folder / n).read_bytes()).digest() in labelled]
    if known:
        raise SystemExit(f"{len(known)} of these are labelled clips from the dataset, not test clips: {known[:5]}")
    print(f"Compared with {len(labelled)} labelled clips" if labelled else "No krak_dataset here, so not compared with it")


def count(folder, info):
    """The CNNs' likeliest count for every clip, in the order of info.csv."""
    ears, ticks = Ears(), {}
    for name in info:
        try:
            ticks[name] = int(ears.hear((folder / name).read_bytes(), info[name]).argmax())
        except (Exception, SystemExit) as e:  # Ears stops the program itself if a clip has the wrong shape
            raise SystemExit(f"Can't use {name}: {e}\nNothing was written.")
    return ticks


def check_file(path, names):
    """Read the finished file again and check it against the guide's rules."""
    with open(path, newline="", encoding="utf-8") as f:
        header, *rows = csv.reader(f)
    assert header == ["file", "ticks"], header
    assert sorted(r[0] for r in rows) == sorted(names), "not exactly one row per clip"
    assert all(len(r) == 2 and r[1] in list("0123456") for r in rows), "ticks must be a whole number from 0 to 6"


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    folder, out = Path(sys.argv[1]), Path("predictions.csv").resolve()
    if out.exists():  # or an old file could pass for the new one after a failure
        raise SystemExit(f"{out} already exists. Move it away first.")
    info = read_info(sys.argv[2])
    check_clips(folder, info)
    ticks = count(folder, info)
    draft = out.with_suffix(".part")  # gets its real name only after passing the checks
    with open(draft, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("file", "ticks"), *ticks.items()])
    check_file(draft, info)
    draft.rename(out)
    print(f"Wrote {out}: {len(ticks)} clips, {len(ticks)} rows, all checks passed")


if __name__ == "__main__":
    main()
