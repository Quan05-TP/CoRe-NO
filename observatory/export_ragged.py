"""Export unequal bootstrap strata in a common CSV without modifying any score.

H17/H18 freezes precede the discovery of a heterogeneous set of columns in
ablation.csv. Only pad this human-readable table. The frozen score routine
continues to compute every statistic and write the authoritative JSON.
"""
from pathlib import Path
import importlib
import sys


def pad(rows):
    keys=list(dict.fromkeys(key for row in rows for key in row))
    return [{k:row.get(k,"")for k in keys}for row in rows]


def main(version,root,replay,pin,destination):
    if version not in ("17","18","19"):
        raise ValueError("version")
    scorer=importlib.import_module("observatory.h"+version+".score")
    writer=scorer.csvfile

    def csvfile(path,rows):
        return writer(path,pad(rows)if path.name=="ablation.csv"else rows)
    scorer.csvfile=csvfile
    try:
        scorer.main(Path(root),Path(replay),pin,Path(destination))
    finally:
        scorer.csvfile=writer


if __name__=="__main__":
    main(*sys.argv[1:])
