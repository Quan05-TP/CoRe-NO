"""Independent acceptance, commit and scoring commands for the fixed pair."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import seal, study, model


def roots(parent,prefix):
    return [parent/(prefix+s) for s in ("pool","loo")]


def accept(folder):
    pins={}
    for f in sorted((folder/"forecast").glob("*.npz")):
        with np.load(f,allow_pickle=False) as z:
            r=json.loads(str(z["meta"].item()))
            steps=3072 if r["arm"] in model.NEURAL else 0
            if r["steps"]!=steps or r["seconds"]>60 or r["budget"]!=60:
                raise ValueError("protocol mismatch "+f.name)
            if r["task"]==study.HELD[-1]:
                pins[f.name]=hashlib.sha256(z["pred"].tobytes()).hexdigest()
    return pins


def both(parent,prefix,cache):
    pair=roots(parent,prefix)
    pins=[accept(d) for d in pair]
    if len(pins[0])!=len(study.SEEDS)*len(study.METHODS):
        raise ValueError("incomplete combined predictions")
    # GPU kernels need not be bitwise identical across separate training runs.
    # Record discrepancies instead of picking whichever repeat looks better.
    print("nonidentical duplicate predictions",sum(pins[1].get(k)!=v for k,v in pins[0].items()))
    return [seal.commit(d,cache,study.HELD,study.METHODS,study.SEEDS) for d in pair]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("commit","score"))
    p.add_argument("parent",type=Path)
    p.add_argument("prefix")
    p.add_argument("cache",type=Path)
    p.add_argument("--hashes",nargs=2)
    a=p.parse_args()
    digests=both(a.parent,a.prefix,a.cache)
    print("sealed",*digests,flush=True)
    if a.action=="score":
        if digests!=a.hashes:
            raise ValueError("supply the independently saved pair of digests")
        for root,digest in zip(roots(a.parent,a.prefix),digests):
            print(root,len(seal.score(root,a.cache,digest)["receipts"]),flush=True)


if __name__=="__main__":
    main()
