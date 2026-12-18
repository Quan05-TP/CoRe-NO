"""Run one paired-site geometry per fresh process. Original H2 labels are already open."""
from pathlib import Path
import argparse
import numpy as np
from evolve import panel


def sites():
    # Two top, two right, two bottom and one left normal pair.
    # The fifteenth site provides extra inner boundary coverage on the left.
    inner = [(4, 7), (4, 12), (7, 15), (12, 15),
             (15, 12), (15, 7), (12, 4), (7, 4)]
    outer = [(2, 7), (2, 12), (7, 17), (12, 17),
             (17, 12), (17, 7), (12, 2)]
    mask = np.zeros_like(panel.MASK)
    mask[tuple(np.array(inner + outer).T)] = True
    return mask


def setup():
    # Install before importing any predictor. Dispersion imports the array by reference.
    import sys
    if any(m in sys.modules for m in ("phase.neural", "evolve.dispersion", "phase.spectrum")):
        raise RuntimeError("start a new Python process before selecting a geometry")
    panel.MASK[:] = sites()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export", "train", "analytic", "score"))
    p.add_argument("root", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--slot", type=int, choices=range(8))
    a = p.parse_args()
    setup()
    public, models, output = (a.root / k for k in ("public", "models", "output"))
    if a.action == "export":
        panel.export(a.raw, public)
        return
    from . import train_confirm, holdout
    if a.action == "analytic":
        holdout.analytic(public, output)
    elif a.action == "train":
        if a.slot is None or train_confirm.torch.cuda.device_count() != 1:
            raise ValueError("one visible card and a slot required")
        train_confirm.train(public, models, a.slot)
        holdout.query(public, output, models, a.slot)
    else:
        pin = holdout.seal(a.raw, public, output)
        print(pin, flush=True)
        holdout.score(a.raw, public, output, pin)


if __name__ == "__main__":
    main()
