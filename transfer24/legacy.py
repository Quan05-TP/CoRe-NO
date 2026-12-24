"""Post-mortem channel and boundary diagnostics on the spent H21 release."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from . import resonance as R


def history(work):
    path = work/"h21"/"Damped"
    f = path/"cohort.json"
    if sha256(f.read_bytes()).hexdigest() != "3935f532cb0824d10fe5ba537e95d5c06dbc6f7c9664d1d2d4523622d4a08164":
        raise ValueError("H21 roster")
    ledger = json.loads(f.read_bytes())
    x = np.load(work/"h21b"/"table.npz",allow_pickle=False)["x"]
    x = x[np.argsort(np.random.default_rng(128131).permutation(1200))]
    delta = []
    for i, r in enumerate(ledger["entries"]):
        path2 = path/"reference"/f"{i}.npz"
        if (r["input"] != sha256(x[i].tobytes()).hexdigest() or
                r["response"] != sha256(path2.read_bytes()).hexdigest()):
            raise ValueError(i)
        with np.load(path2,allow_pickle=False) as z:
            delta.append(z["delta"])
    return x,np.stack(delta)


def diagnostic(work,indices):
    import h5py
    with h5py.File(work/"h21"/"raw"/"damped.h5","r") as h:
        g = h["test"]
        for j in indices:
            u = g["states"][j,0].transpose(2,0,1).astype(float)
            c,k = float(g["c"][j]),float(g["k"][j])
            e = lambda x: np.linalg.norm(x-u)/np.linalg.norm(u)
            errs = [e(R.propagate(u[0],c,k,np.arange(30),b)) for b in (0,1,2)]
            yield j,c,*errs


if __name__ == "__main__":
    a = np.array(list(diagnostic(Path(sys.argv[1]),range(0,1200,10))))
    for level in (0,25,50,75,95,100):
        print(level, np.percentile(a[:,2:],level,axis=0))
