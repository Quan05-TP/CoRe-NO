"""Recheck the sealed outputs using the two labeled archives, on the training host."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from evolve import review


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(raw, root):
    seal = json.loads((root / "seal.json").read_bytes())
    scores = json.loads((root / "scored.json").read_bytes())
    if scores["seal"] != digest(root / "seal.json") or set(scores["scores"]) != set(seal["predictions"]):
        raise ValueError(f"Broken score ledger in {root}")
    targets = review._targets(raw, seal)
    seen = {}
    for name, pin in seal["predictions"].items():
        task, arm, seed, suffix = name.split(".")
        pred = root / "pred" / name
        score = root / "scores" / name
        timing = json.loads((root / "timing" / (pred.stem + ".json")).read_bytes())
        if digest(pred) != pin or pin != timing["prediction_sha256"] or digest(score) != scores["scores"][name]:
            raise ValueError(f"Hash mismatch for {name}")
        key = (task, pin)
        if key in seen:
            if seen[key] != scores["scores"][name]:
                raise ValueError(f"Inconsistent duplicate {name}")
            continue
        seen[key] = scores["scores"][name]
        y, ids = targets[task]
        with np.load(pred, allow_pickle=False) as data:
            metrics = review._metrics(data["pred"], y)
        with np.load(score, allow_pickle=False) as data:
            if tuple(data["group"]) != ids:
                raise ValueError(f"Group mismatch for {name}")
            for k, v in metrics.items():
                if not np.array_equal(data[k], v):
                    raise ValueError(f"Metric mismatch for {name} / {k}")
    print(root, len(seal["predictions"]), len(seen), scores["seal"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    for folder in args.roots:
        verify(args.raw, folder)
