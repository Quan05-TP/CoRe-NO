"""Reserve H25 pressure trajectories at the same elapsed frame indices."""
from pathlib import Path
import numpy as np
import sys
from transfer24.archive import WAVES, write, doc
SIZE = 480
OFFSETS = tuple(range(9012-7008,9492-7008))

def pde(root, work, threads):
    from observatory.h19 import pdegym as P
    from observatory.h20.collect import parallel
    old = set()
    raw = root/"sealed"
    for k in WAVES:
        for p in (work/"h19"/k/"training").glob("*.npz"):
            with np.load(p, allow_pickle=False) as f:
                old.add(str(f["initial"]))
        for top in (work/"h19", work/"h20", root.parent/"CoReNO-H22"/"sealed",
                    root.parent/"CoReNO-H23"/"sealed", root.parent/"CoReNO-H24"/"sealed"):
            for f in (top/k/"proof").glob("*.json"):
                old.add(doc(f)["initial"])
    if len(old) != 2296:
        raise ValueError(("previous starts", len(old)))
    for k in WAVES:
        file = raw/k/"shard.json"
        if not file.exists():
            tab = P.catalogue(raw, k, OFFSETS)
            write(file, dict(path=P.url(k), size=P.PDE[k][2], table=tab))
        positions = P.catalogue(raw, k)
        if sorted(map(int, positions)) != list(OFFSETS):
            raise ValueError("addresses")
        if len(set(t for g in positions.values() for t in g)) != P.PDE[k][1]*SIZE:
            raise ValueError("chunk overlap")
        parallel(OFFSETS, lambda i:P.sample(raw, k, i), threads)
        new = set()
        for i in OFFSETS:
            r = doc(raw/k/"proof"/f"{i}.json")
            if r["initial"] in old | new or r["global_id"] != 7008+i:
                raise ValueError(("overlap", k, i))
            new.add(r["initial"])
        print(k, len(old), len(new), flush=True)
        old |= new


if __name__=="__main__":
    pde(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
