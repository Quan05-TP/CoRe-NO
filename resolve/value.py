"""Upper bound on the value of knowing the law, with the same menu and prior."""
import json
import argparse
from pathlib import Path
import numpy as np
from .policy import plan


def bound(ratios):
    loss = ratios.mean(2)
    prior = loss.mean(0)
    original = prior[0]
    static = prior.min()
    perfect = loss.min(1).mean()
    return dict(hold=float(original), fixed=float(static), known_law=float(perfect),
                best_index=int(prior.argmin()),
                room_pct=float(100*(1-perfect/static)),
                max_total_gain_pct=float(100*(1-perfect/original)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file",type=Path)
    result = bound(plan())
    with p.parse_args().file.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result)
