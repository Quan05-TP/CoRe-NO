"""Independent second holdout using the five-frame protocol.

python -Bu -m phase.confirm IDENT CHRONOS LEGACY EVOLVE H1 OUT --workers 12

Regenerate H1 group assignments before selecting H2. The development
archives are byte-identical to both earlier exports. No H1 test responses
are opened. The new archives contain labels and require separate export.
"""
import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np

from . import data
from evolve import data as old
from ident import panels, public_grid as grid


def _plan(ident,chrono,legacy,evolve,first,task):
    name = task+".source.json"
    expected,groups = data._plan(ident,chrono,legacy,evolve,task)
    meta = json.loads((first/name).read_bytes())
    for k,v in expected.items():
        if k!="splits" and meta.get(k)!=v:
            raise ValueError("changed H1 protocol "+task+" "+k)
    for s in ("train","val"):
        if meta["splits"][s]!=expected["splits"][s]:
            raise ValueError("changed H1 development split "+task)
    part = meta["splits"]["test"]
    path = first/f"{task}.test.npz"
    if (part["count"]!=64 or set(part["ranges"])!=set(groups)
            or panels.digest(path)!=part["sha256"]):
        raise ValueError("changed H1 test split "+task)
    with np.load(path,allow_pickle=False) as z:
        if z["group"].tolist()!=groups:
            raise ValueError("changed H1 group order "+task)
    used = old._groups(meta)
    for root in (ident,chrono,legacy,evolve):
        used.update(old._groups(json.loads((root/name).read_bytes())))
    if len(used)!=meta["excluded_trajectory_count"]+64:
        raise ValueError("unexpected prior overlap "+task)
    selected = old._select(task,meta["files"],used)
    if len(selected)!=len(set(selected)) or len(selected)!=64 or set(selected)&used:
        raise ValueError("overlapping or incomplete H2 "+task)
    meta["exclusions"].append(panels.digest(first/name))
    meta.update(excluded_trajectory_count=len(used),holdout="H2")
    return meta,selected


def compile_task(ident,chrono,legacy,evolve,first,out,task,workers=12):
    meta,groups = _plan(ident,chrono,legacy,evolve,first,task)
    folder = out/("cache_"+task)
    folder.mkdir(exist_ok=True,parents=True)
    for split in ("train","val"):
        name = f"{task}.{split}.npz"
        bits = (first/name).read_bytes()
        if grid._sha(bits)!=meta["splits"][split]["sha256"] or bits!=(evolve/name).read_bytes():
            raise ValueError("invalid development archive "+name)
        data._save(out/name,bits)
    start = time.monotonic()
    print(task,"start",meta["test_partition"],flush=True)
    results = {}
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(4):
            jobs = {pool.submit(old._sample,meta,g,folder,None):g for g in groups if g not in results}
            for f in as_completed(jobs):
                try:
                    results[jobs[f]] = f.result()
                except RuntimeError:
                    continue
                if len(results)%8==0:
                    print(task,len(results),round(time.monotonic()-start),flush=True)
            if len(results)==len(groups):
                break
    if len(results)!=len(groups):
        raise RuntimeError(f"missing {len(groups)-len(results)} trajectories, rerun to resume")
    x,y,pins = zip(*(results[g] for g in groups))
    packet = BytesIO()
    np.savez(packet,x=np.stack(x),y=np.stack(y),group=np.asarray(groups))
    bits = packet.getvalue()
    data._save(out/f"{task}.test.npz",bits)
    meta["splits"]["test"] = dict(count=len(groups),sha256=grid._sha(bits),ranges=dict(zip(groups,pins)))
    data._save(out/f"{task}.source.json",(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode())
    print(task,"done",round(time.monotonic()-start),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ident","chrono","legacy","evolve","first","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--tasks",nargs="+",choices=data.TASKS,default=list(data.TASKS))
    p.add_argument("--workers",type=int,default=12)
    a = p.parse_args()
    roots = (a.ident,a.chrono,a.legacy,a.evolve,a.first)
    if not 1<=a.workers<=32 or a.out.resolve() in {v.resolve() for v in roots}:
        p.error("use a separate output and 1..32 workers")
    for task in a.tasks:
        compile_task(*roots,a.out,task,a.workers)
