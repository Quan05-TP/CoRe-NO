"""Reproduce the five-frame task on a fresh disjoint trajectory holdout.

python -Bu -m phase.data IDENT CHRONOS LEGACY EVOLVE OUT --workers 12

Reuse the Evolve development archives byte for byte. Acoustic uses the
official test split. CFD and RB use custom unseen subsets of the official
training split. RB excludes all early pilot settings and balances 26
remaining parameter pairs. Targets must be isolated before training.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np

from evolve import data as old
from ident import panels, public_grid as grid


TASKS = tuple(old.ANCHOR)


def _plan(ident,chrono,legacy,evolve,task):
    name = task+".source.json"
    previous = json.loads((evolve/name).read_bytes())
    origin,rows,_ = old._plan(ident,chrono,legacy,task)
    for key,value in origin.items():
        if key!="splits" and previous.get(key)!=value:
            raise ValueError("changed prior protocol "+task+" "+key)
    for split,groups in rows.items():
        part = previous["splits"][split]
        if set(part["ranges"])!=set(groups) or part["count"]!=len(groups):
            raise ValueError("changed prior trajectory set "+split)
    used = old._groups(previous)
    for folder in (ident,chrono,legacy):
        used.update(old._groups(json.loads((folder/name).read_bytes())))
    groups = old._select(task,previous["files"],used)
    if len(set(groups))!=64 or set(groups)&used:
        raise ValueError("overlapping or incomplete holdout")
    previous["exclusions"].append(panels.digest(evolve/name))
    previous.update(excluded_trajectory_count=len(used),
                    development="verbatim Evolve train and validation",
                    test_policy="next disjoint candidates under evolve-v1")
    return previous,groups


def _save(path,bits):
    if path.is_symlink() or (path.exists() and panels.digest(path)!=grid._sha(bits)):
        raise ValueError("conflicting output "+path.name)
    if not path.exists():
        grid._save(path,bits)


def compile_task(ident,chrono,legacy,evolve,out,task,workers=12):
    meta,groups = _plan(ident,chrono,legacy,evolve,task)
    folder = out/("cache_"+task)
    folder.mkdir(exist_ok=True,parents=True)
    for split in ("train","val"):
        name = f"{task}.{split}.npz"
        bits = (evolve/name).read_bytes()
        if grid._sha(bits)!=meta["splits"][split]["sha256"]:
            raise ValueError("invalid development archive "+name)
        _save(out/name,bits)
    start = time.monotonic()
    print(task,"start",meta["test_partition"],flush=True)
    results = {}
    pending = list(groups)
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(4):
            jobs = {pool.submit(old._sample,meta,g,folder,None):g for g in pending}
            pending = []
            for f in as_completed(jobs):
                g = jobs[f]
                try:
                    results[g] = f.result()
                except RuntimeError:
                    pending.append(g)
                    continue
                if len(results)%8==0:
                    print(task,len(results),round(time.monotonic()-start),flush=True)
            if not pending:
                break
    if pending:
        raise RuntimeError(f"missing {len(pending)} trajectories, rerun to resume")
    x,y,pins = zip(*(results[g] for g in groups))
    packet = BytesIO()
    np.savez(packet,x=np.stack(x),y=np.stack(y),group=np.asarray(groups))
    data = packet.getvalue()
    _save(out/f"{task}.test.npz",data)
    meta["splits"]["test"] = dict(count=len(groups),sha256=grid._sha(data),ranges=dict(zip(groups,pins)))
    _save(out/f"{task}.source.json",(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode())
    print(task,"done",round(time.monotonic()-start),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ident","chrono","legacy","evolve","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--workers",type=int,default=12)
    a = p.parse_args()
    roots = (a.ident,a.chrono,a.legacy,a.evolve)
    if not 1<=a.workers<=32 or a.out.resolve() in {v.resolve() for v in roots}:
        p.error("use a separate output and 1..32 workers")
    for task in a.tasks:
        compile_task(*roots,a.out,task,a.workers)
