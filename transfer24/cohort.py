"""Curator-only cohort checks with no load of reference arrays."""
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np
from observatory.h15.ranges import sha, read, npfile, write
from observatory.h22 import bank, panel
from . import archive as A, kon as K, download as D

SOURCES = (*A.WAVES, "DampedVal", "Extreme", K.NAME)
WIDTHS = (1, 1, 10, 10, len(K.CUTS))
P = 4379047


def order(n):
    return np.random.default_rng(P).permutation(n)


def projected(x, n):
    if x.shape == (13, 20, 20) and n == 1:
        i,j,t = np.array(A.doc(Path(bank.__file__).with_name("geometry.json"))["grid"]).T
        if x[:, 5:15, 5:15].any():
            raise ValueError("mask")
        x = x[12+t, i, j][None, :]
    if x.shape != (n, 124) or not np.isfinite(x).all() or x.dtype != "<f4":
        raise ValueError("exteriors")
    return x


def roster(home):
    folder = home/"sealed"
    prior = set()
    for key in A.WAVES:
        for i in A.OFFSETS:
            r = A.doc(folder/key/"proof"/f"{i}.json")
            if r["initial"] in prior or r["global_id"] != 7008+i or r["frame"] != (18 if key == "Wave-Layer" else 13):
                raise ValueError(("pde", key, i))
            prior.add(r["initial"])
            yield key, i, 1, r
    # Admission was determined on whole clusters with Extreme first.
    for key, total in (("DampedVal",1200), ("Extreme",120)):
        summary = A.doc(folder/key/"archive.json")
        if summary["pin"] != D.PINS[key][2] or summary["rows"] != total:
            raise ValueError(key)
        dropped = summary["dropped"]
        if 10*len(dropped)+summary["eligible"] != total:
            raise ValueError("eligibility")
        for i in range(total//10):
            r = A.doc(folder/key/"proof"/f"{i}.json")
            if r["eligible"] != (i not in dropped) or r["source_sha"] != D.PINS[key][2]:
                raise ValueError("drops")
            if i in dropped:
                continue
            if r["n"] != 10 or r["index"] != i or len(set(r["initial"])) != 10 or prior.intersection(r["initial"]):
                raise ValueError("overlap")
            prior.update(r["initial"])
            yield key, i, 10, r
    info = A.doc(folder/K.NAME/"source.json")
    if A.doc(home/"raw"/"zen.json")["md5"] != D.CHECK or info != K.roster(home):
        raise ValueError("source")
    for i in range(4*K.PART):
        if i in info["withheld"]:
            continue
        r = A.doc(folder/K.NAME/"proof"/f"{i}.json")
        if (r["initial"] in prior or r["index"] != i or r["part"] != i//K.PART or
                r["row"] != i%K.PART or tuple(r["cuts"]) != K.CUTS or r["n"] != len(K.CUTS)):
            raise ValueError("convection")
        prior.add(r["initial"])
        yield K.NAME, i, len(K.CUTS), r


def old_inputs(home, work):
    a = panel.exterior.release([work/"h20b", work/"h21b", work/"h21p"])
    b = panel.release(home.parent/"CoReNO-H22"/"blind")
    path = home.parent/"CoReNO-H23"/"blind"
    manifest = path/"blind.json"
    if (sha(manifest.read_bytes()) != "e037685867c2899cd1eb7bb5746f9d2bd76f609cd612ecdea8376ea436137f02"
            or A.doc(manifest)["table"] != sha((path/"table.npz").read_bytes())):
        raise ValueError("prior table")
    return np.concatenate([a,b,read(path/"table.npz")["x"]])


def collisions(x, old):
    # Repeated exteriors are legitimate difficult cases. Report them.
    counts = {}
    for name, ind in [("pilot",np.arange(16)), ("pool",np.arange(124))] + [
            (m, bank.geometry(m)[1]) for m in bank.MODES]:
        def keys(q):
            a = q[:,ind].astype("<f4")
            a[a==0] = 0  # collapse signed zeros
            return {u.tobytes() for u in a}
        local = keys(x)
        counts[name] = dict(internal=len(x)-len(local), previous=len(local&keys(old)),
                            constant=int((np.ptp(x[:,ind],axis=1)==0).sum()))
    return counts


def release(home, work):
    sealed = home/"sealed"
    entries = []
    tables = []
    counts = {k:0 for k in SOURCES}
    for key,i,n,meta in roster(home):
        a = sealed/key/"cache"/f"{i}.npz"
        b = sealed/key/"reference"/f"{i}.npz"
        if sha(a.read_bytes()) != meta["input"] or sha(b.read_bytes()) != meta["response"]:
            raise ValueError(("hash", key, i))
        rows = projected(read(a)["x"], n)
        tables.append(rows)
        entries.append(dict(key=key, n=n, index=i, meta=meta))
        counts[key] += 1
    if not all(counts.values()):
        raise ValueError("missing source")
    x = np.concatenate(tables)
    x = np.ascontiguousarray(x[order(len(x))])
    metrics = collisions(x, old_inputs(home, work))
    file = sealed/"cohort.json"
    write(file, dict(entries=entries, counts=counts, checks=metrics))
    where = home/"blind"
    npfile(where/"table.npz", x=x)
    write(where/"blind.json", dict(cohort=sha(file.read_bytes()), n=len(x),
                                   table=sha((where/"table.npz").read_bytes())))
    print(counts, metrics)
    print(len(x), len(entries), sha((where/"blind.json").read_bytes()), sha256(x.tobytes()).hexdigest())


if __name__ == "__main__":
    release(*map(Path, sys.argv[1:]))
