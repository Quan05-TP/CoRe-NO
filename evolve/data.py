"""Five consecutive exteriors and the next two interior responses.

python -Bu -m evolve.data IDENT CHRONOS OUT --legacy EARLY --workers 12

IDENT is the public_grid source directory, CHRONOS the preceding full
masked export, EARLY an optional preliminary export to exclude as well.
Only Acoustic uses an official test partition. CFD and RB use new,
disjoint custom holdouts drawn from official training trajectories.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from pathlib import Path
import threading
import time

import numpy as np
import requests
from urllib3.exceptions import HTTPError

from chronos.download import EARLY_TEST, PILOT
from ident import public_grid as grid, crossfield, panels


ANCHOR = {"CFD":10, "Acoustic":50, "RB":100}
COUNTS = dict(train=192,val=48,test=64)
_session = threading.local()


def _groups(meta):
    return {g for part in meta["splits"].values()
            for g in part.get("ranges",part.get("ranges_sha256",{}))}


def _select(task, files, used):
    def key(g):
        return grid._sha(("evolve-v1|"+g).encode())
    if task=="CFD":
        pool = [f"CFD-{i:05d}" for i in range(files["CFD"]["shape"][0])]
    else:
        prefix = "RB-train-" if task=="RB" else "Acoustic-test-"
        strata = {}
        for stem,f in files.items():
            if not stem.startswith(prefix):
                continue
            if task=="RB" and stem.split("Rayleigh_")[-1] in PILOT+EARLY_TEST:
                continue
            items = [f"{stem}-{i:03d}" for i in range(f["shape"][0])]
            strata[stem] = sorted(set(items)-used,key=key)
        if task=="RB":
            if len(strata)!=26 or min(map(len,strata.values()))<3:
                raise ValueError("incomplete RB conditions")
            # Round robin for a 2 or 3 trajectory allocation per condition.
            pool = [strata[s][i] for i in range(3) for s in sorted(strata,key=key)]
            return pool[:64]
        pool = [g for rows in strata.values() for g in rows]
    selected = sorted(set(pool)-used,key=key)[:64]
    if len(selected)!=64:
        raise ValueError("insufficient new test trajectories")
    return selected


def _plan(ident, chrono, legacy, task):
    name = task+".source.json"
    older = json.loads((ident/name).read_bytes())
    prev = json.loads((chrono/name).read_bytes())
    if (older["task"]!=task or prev["task"]!=task or prev["exclusion_manifest"]!=panels.digest(ident/name)
            or prev["observed_frames"][-1]!=ANCHOR[task]):
        raise ValueError("incompatible earlier manifest")
    used = _groups(older)|_groups(prev)
    pins = [panels.digest(ident/name),panels.digest(chrono/name)]
    if legacy:
        extra = json.loads((legacy/name).read_bytes())
        if extra["task"]!=task:
            raise ValueError("wrong legacy task")
        pins.append(panels.digest(legacy/name))
        used.update(_groups(extra))
    rows = {}
    for split in ("train","val"):
        p = chrono/f"{task}.{split}.npz"
        if panels.digest(p)!=prev["splits"][split]["sha256"]:
            raise ValueError("changed source panel")
        with np.load(p,allow_pickle=False) as packet:
            rows[split] = packet["group"].tolist()
    rows["test"] = _select(task,prev["files"],used)
    if (any(len(rows[k])!=n for k,n in COUNTS.items()) or used.intersection(rows["test"])
            or len(set(sum(rows.values(),[])))!=sum(COUNTS.values())):
        raise ValueError("overlapping trajectory selection")
    last = ANCHOR[task]
    meta = dict(task=task,observed_frames=list(range(last-4,last+1)),target_frames=[last+1,last+2],
                files=prev["files"],revision=prev["revision"],source_url=prev["source_url"],
                observed_field=prev["observed_field"],target_field=prev["observed_field"],
                exclusions=pins,selection="evolve-v1",splits={},
                test_partition="official test" if task=="Acoustic" else "custom holdout from official train",
                excluded_conditions=list(PILOT+EARLY_TEST) if task=="RB" else [],
                pooling="index-space cell means with masked central half")
    return meta,rows,prev


def _range(meta,g):
    task = meta["task"]
    stem,idx = g.rsplit("-",1)
    f = meta["files"][stem]
    n,t,h,w = f["shape"]
    first = ANCHOR[task]-4
    i = int(idx)
    size = h*w*4
    start = f["offset"]+(i*t+first)*size
    url = f["url"]
    if task=="CFD":
        valid = (url==grid.CFD and f["bytes"]==grid.SIZE and f["offset"]==13762562048
                 and f["shape"]==[10000,21,128,128])
    else:
        repo,rev,_,_,shape = grid.WELL[task]
        _,sub,name = stem.split("-",2)
        url = url.replace("https://hf-mirror.com/","https://huggingface.co/")
        valid = ((h,w)==shape and rev==meta["revision"] and
                 url==f"https://huggingface.co/datasets/polymathic-ai/{repo}/resolve/{rev}/data/{sub}/{name}.hdf5")
    if not valid or not 0<=i<n or first+7>t or start<0 or start+7*size>f["bytes"]:
        raise ValueError("invalid source offset "+g)
    return url,start,7*size,f["bytes"],(h,w)


def _request(url,start,size,total):
    if not hasattr(_session,"http"):
        _session.http = requests.Session()
    end = start+size-1
    headers = {"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}
    with _session.http.get(url,headers=headers,stream=True,timeout=(10,40)) as response:
        if response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{end}/{total}":
            raise ValueError("invalid HTTP range")
        raw = response.raw.read(size+1)
    if len(raw)!=size:
        raise ValueError("truncated range")
    return raw


def _project(raw,shape):
    z = np.frombuffer(raw,dtype="<f4").reshape(7,*shape)
    x = crossfield._exterior(z[:5]).astype("f4")
    y = panels.coarsen(z[5:])[:,panels.CORE].astype("f4")
    if x[:,panels.CORE].any() or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid masked sample")
    return x,y


def _sample(meta,group,folder,reference):
    path = folder/(group+".npz")
    pin = path.with_suffix(".sha256")
    url,start,size,total,shape = _range(meta,group)
    if path.is_file() and pin.is_file() and panels.digest(path)==pin.read_text():
        with np.load(path,allow_pickle=False) as z:
            if str(z["anchor"])==str(reference):
                x,y = z["x"],z["y"]
                if (x.shape==(5,20,20) and y.shape==(2,100) and not x[:,panels.CORE].any()
                        and np.isfinite(x).all() and np.isfinite(y).all()):
                    return x,y,str(z["digest"])
    for attempt in range(9):
        try:
            host = url if attempt%2==0 else url.replace("huggingface.co/","hf-mirror.com/")
            raw = _request(host,start,size,total)
            break
        except (OSError,ValueError,requests.RequestException,HTTPError) as error:
            print(f"retry {group} {attempt+1} {type(error).__name__}",flush=True)
            if attempt==8:
                raise RuntimeError("download failed "+group) from None
            time.sleep(min(10,2**attempt))
    if reference:
        first = 2 if meta["task"]=="CFD" else 4
        if grid._sha(raw[first*(size//7):5*(size//7)])!=reference:
            raise ValueError("changed shared frame "+group)
    x,y = _project(raw,shape)
    digest = grid._sha(raw)
    b = BytesIO()
    np.savez(b,x=x,y=y,digest=digest,anchor=str(reference))
    grid._save(path,b.getvalue())
    grid._save(pin,grid._sha(b.getvalue()).encode())
    return x,y,digest


def compile_task(ident,chrono,out,task,workers=12,legacy=None):
    meta,rows,prev = _plan(ident,chrono,legacy,task)
    folder = out/("cache_"+task)
    folder.mkdir(exist_ok=True,parents=True)
    start = time.monotonic()
    print(task,"start",meta["test_partition"],flush=True)
    def run(split,g):
        ref = None if split=="test" else prev["splits"][split]["ranges"][g]["observations"][-1]
        return _sample(meta,g,folder,ref)
    results = {}
    pending = [(s,g) for s,groups in rows.items() for g in groups]
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(3):
            queue = {pool.submit(run,s,g):(s,g) for s,g in pending}
            pending = []
            for f in as_completed(queue):
                s,g = queue[f]
                try:
                    results[g] = f.result()
                except RuntimeError:
                    pending.append((s,g))
                    continue
                i = len(results)
                if i%8==0:
                    print(task,"completed",i,"elapsed",round(time.monotonic()-start),flush=True)
                if not all(k in results for k in rows[s]):
                    continue
                x,y,pins = zip(*(results[k] for k in rows[s]))
                packet = BytesIO()
                np.savez(packet,x=np.stack(x),y=np.stack(y),group=np.asarray(rows[s]))
                data = packet.getvalue()
                path = out/f"{task}.{s}.npz"
                if path.exists() and panels.digest(path)!=grid._sha(data):
                    raise ValueError("different existing output "+str(path))
                if not path.exists():
                    grid._save(path,data)
                meta["splits"][s] = dict(count=len(x),sha256=grid._sha(data),ranges=dict(zip(rows[s],pins)))
                print(task,s,"saved",len(x),flush=True)
            if not pending:
                break
            print(task,"remaining",len(pending),flush=True)
    if pending:
        raise RuntimeError(f"{len(pending)} missing trajectories, rerun to resume")
    grid._save(out/(task+".source.json"),(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode())
    print(task,"done",round(time.monotonic()-start),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ident","chrono","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--legacy",type=Path)
    p.add_argument("--tasks",nargs="+",choices=tuple(ANCHOR),default=list(ANCHOR))
    p.add_argument("--workers",type=int,default=12)
    a = p.parse_args()
    if not 1<=a.workers<=32 or a.out.resolve() in {v.resolve() for v in (a.ident,a.chrono,a.legacy) if v}:
        p.error("use a separate output and 1..32 workers")
    for task in a.tasks:
        compile_task(a.ident,a.chrono,a.out,task,a.workers,a.legacy)
