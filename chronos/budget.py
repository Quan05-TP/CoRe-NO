"""Post-score envelope over the two 75-scalar layouts."""
import argparse
from pathlib import Path

import numpy as np

from . import report
from .experiment import EXTERNAL


def run(root,draws=10000):
    values, groups, arms, seeds, _ = report._read(root/"three")
    one, groups_one, arms_one, seeds_one, _ = report._read(root/"one")
    if (groups,arms,seeds)!=(groups_one,arms_one,seeds_one):
        raise ValueError("incompatible objects or methods")
    controls = [layout+"_"+a for layout in ("three","one") for a in EXTERNAL]
    items = {k:np.concatenate((values[k][[arms.index("Transfer")]],
                               values[k][[arms.index(a) for a in EXTERNAL]],
                               one[k][[arms.index(a) for a in EXTERNAL]])) for k in values}
    rows = report._evaluate(items,groups,["Transfer"]+controls,"Transfer",
                            {"either75":controls},draws)
    report._csv(root/"three"/"report"/"either75.csv",rows)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
