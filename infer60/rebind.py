"""Prepare a separate Linux source tree for an independently committed rerun.

No entry point imports this helper. Execute it explicitly after recording a
replacement SHA outside the experiment directory. It checks the on-disk file
and the old pinned literal, copies Python and shell sources, and substitutes
exactly one literal per requested item in a *new* directory. No data is copied.
"""
import argparse
import difflib
import hashlib
from pathlib import Path
import re

FILES = {
    "split60": ("split60a/manifest.json", "holdout.py", 'assert pkey=="'),
    "lock60": ("orders60a/locked.json", "prospect.py", 'ORIGINAL="'),
    "seal60": ("fore60a/sealed.json", "verify60.py", 'KEY="'),
    "split61": ("split61a/manifest.json", "prospect.py", 'REGISTER="'),
    "seal61": ("forecast61a/sealed.json", "verify61.py", 'SEAL="'),
    "split62": ("split62a/manifest.json", "ledger62.py", 'REGISTER="'),
    "split63": ("split63a/manifest.json", "ledger63.py", 'REGISTER="'),
    "lock62": ("orders62a/lock.json", "ledger63.py", 'BASE_LOCK="'),
    "budget62": ("orders62a/budget.csv", "ledger63.py", 'BUDGET="'),
    "prior62": ("split62a/manifest.json", "steward63.py", 'assert previous=="'),
    "prior63": ("split63a/manifest.json", "deposit65.py", 'H63="'),
    "split65": ("split65a/manifest.json", "ledger65.py", 'REGISTER="'),
}


def bind(root, run, dest, pins):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if not pins or not set(pins) <= FILES.keys():
        raise ValueError(sorted(pins))
    files = {}
    for package in ("reach53", "interval46", "infer60"):
        for path in (root/package).iterdir():
            if path.suffix == ".py" or (package == "infer60" and path.suffix == ".sh"):
                files[path.relative_to(root)] = path.read_bytes()
        if not any(p.parts[0] == package for p in files):
            raise FileNotFoundError(package)
    old = files.copy()
    for name, digest in sorted(pins.items()):
        relative, module, prefix = FILES[name]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid digest for {name}")
        if hashlib.sha256((run/relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Commitment mismatch for {name}")
        loc = Path("infer60", module)
        pattern = re.escape(prefix.encode()) + b'[0-9a-f]{64}"'
        files[loc], n = re.subn(pattern, (prefix+digest+'"').encode(), files[loc])
        if n != 1:
            raise ValueError(f"Expected one literal in {loc}")
        print(name, digest)
    dest.mkdir(parents=True)
    for path, data in sorted(files.items()):
        target = dest/path
        target.parent.mkdir(exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
        if old[path] != data:
            print("".join(difflib.unified_diff(old[path].decode().splitlines(True),
                data.decode().splitlines(True), str(path), str(path), n=0)), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("pins", nargs="+", metavar="NAME=SHA256")
    args = parser.parse_args()
    entries = dict(s.split("=", 1) for s in args.pins)
    if len(entries) != len(args.pins):
        parser.error("A pin name was repeated")
    bind(Path(__file__).resolve().parents[1], args.run, args.dest, entries)


if __name__ == "__main__":
    main()
