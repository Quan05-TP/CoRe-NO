"""Construct only the reserved H41 responses. Keep all bodies outside Git."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from pulse38 import temperature as T
from reach33 import rooms as A

ROOMS = range(64, 100)
SEEDS = range(43, 67)
RA = T.B.RA


def rooms(meta, dest, workers=2):
    by_name = {r["key"]:r["size"] for r in meta["files"]}
    assert len(by_name)==100 and all(by_name[f"room_{i:03}.hdf5"]==A.SPA for i in ROOMS)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda i: A.room(dest/"held",dest/"scratch",i),ROOMS))


def starts(tree):
    assert tree["sha"] == T.B.SOURCE
    refs = {r["path"]:r["sha"] for r in tree["tree"]}
    old = {refs[T.B.path(ra,seed)] for ra in RA for seed in (42,*T.B.SEEDS)}
    seen = set(old)
    assert len(old)==39
    for seed in SEEDS:
        for ra in RA:
            rel = f"data/checkpoints/ra{ra}/train/baseline{seed}.chk.h5"
            h = refs[rel]
            assert h not in seen and seed not in T.B.SEEDS
            seen.add(h)
            yield rel,h,ra,seed


def convection(tree,dest):
    jobs = list(starts(tree))
    assert len(jobs)==72
    with ThreadPoolExecutor(3) as pool:
        loads = [pool.submit(T.item,dest/"sail",T.A,T.B.SOURCE,rel,h)
                 for rel,h,r,k in jobs]
        for (p,h,ra,i), task in zip(jobs,loads):
            try:
                file,sha = task.result()
            except Exception:
                print("missing",p,flush=True)
                raise
            T.rollout(file,dest/"held",h,ra,i,sha)


def read(path):
    return json.loads(path.read_bytes())
