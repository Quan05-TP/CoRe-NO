"""Compare paired sensors with the original H2 ring on matching examples."""
from pathlib import Path
import argparse
import json
import numpy as np
from chronos import report
from evolve import panel, review
from . import holdout, worker, paired


def checked(raw, folder):
    digest = panel.sha(folder / "seal.json")
    return review._score(raw, folder, panel.TASKS, holdout.ARMS, panel.SEEDS, digest)


def measure(raw, ring, root):
    first, a, g, v = checked(raw, ring)
    second, b, h, w = checked(raw, root / "output")
    if any(first[k] != second[k] for k in ("sources", "arms", "seeds", "tasks", "metrics")) or g != h:
        raise ValueError("nonmatching control")
    rows = []
    for arm in worker.ARMS + ("Modes", "Shrink", "Spectrum", "Transport", "Harmonic", "AKR"):
        idx = first["arms"].index(arm)
        values = {k: np.stack((w[k][idx], v[k][idx])) for k in v}
        label = "Pair_" + arm
        stamp = dict(arms=[label, "Ring_" + arm], seeds=first["seeds"])
        config = {label: {"layout": ["Ring_" + arm]}}
        rows.extend(review._rows(stamp, g, values, config, 10000)[label])
    report._csv(root / "layout.csv", rows)
    ledger = {"H2_ring": a["seal"], "H2_paired": b["seal"],
              "ring": np.argwhere(panel.MASK).tolist(), "paired": np.argwhere(paired.sites()).tolist(),
              "driver": panel.sha(paired.__file__)}
    (root / "layout.json").write_text(json.dumps(ledger, indent=2) + "\n")
    receipts = []
    for t in panel.TASKS:
        for arm in worker.ARMS:
            for slot in panel.SEEDS:
                name = f"{t}.{arm}.{slot}"
                rec = json.loads((root / "models" / (name + ".json")).read_bytes())
                used = json.loads((root / "output" / "timing" / (name + ".json")).read_bytes())
                if not (rec["sha256"] == panel.sha(root / "models" / (name + ".pt")) == used["sha256"]
                        and 0 < rec["seconds"] <= rec["cap_seconds"] == 8
                        and rec["batch"] == 64 and len(rec["validation"]) == 8
                        and "A800" in rec["device"]):
                    raise ValueError(name)
                receipts.append(dict(task=t, **{k: rec[k] for k in
                    ("arm", "seed", "steps", "seconds", "attempted_seconds", "best_step", "params", "sha256")}))
    report._csv(root / "compute.csv", receipts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("raw", "ring", "root"):
        p.add_argument(name, type=Path)
    measure(**vars(p.parse_args()))
