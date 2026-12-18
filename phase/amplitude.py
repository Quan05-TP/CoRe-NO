"""Post-score direction diagnostic. Never use these factors for inference."""
import csv
from pathlib import Path
import math
import sys


def breakdown(rows):
    for row in rows:
        if not row["cosine"]:
            continue
        r, c = float(row["relative_rms"]), float(row["cosine"])
        mse = float(row["relative_mse"])
        floor = 1 - c*c
        if not math.isclose(mse, floor + (r-c)**2, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(row)
        yield dict(task=row["task"], arm=row["arm"], relative_mse=mse,
                   oracle_scalar=c/r, best_scalar_mse=floor, excess=(r-c)**2)


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as f:
        data = list(breakdown(csv.DictReader(f)))
    with Path(sys.argv[2]).open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)
