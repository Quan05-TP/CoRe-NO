"""Three masked observations per fresh trajectory and one hidden response.

python -Bu -m chronos.download external OUT --tasks CFD Acoustic RB RBv --workers 8

Use the ident.public_grid manifests in external to verify exclusions. Run
CFD, Acoustic and RB in separate processes if desired. Run RBv after RB
to reuse its exterior measurements. The raw export includes labels and must
be split into public inputs and separate scoring files before training.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from ident import crossfield, panels, public_grid as grid


FRAMES = {"CFD": (8, 9, 10, 13), "Acoustic": (40, 45, 50, 60),
          "RB": (90, 95, 100, 110), "RBv": (90, 95, 100, 100)}
COUNTS = {t: (192, 48, 35 if t.startswith("RB") else 64) for t in FRAMES}
PILOT = ("1e6_Prandtl_1", "1e6_Prandtl_2", "1e6_Prandtl_5e-1",
         "1e7_Prandtl_1", "1e8_Prandtl_1")
EARLY_TEST = ("1e7_Prandtl_2", "1e7_Prandtl_5e-1", "1e8_Prandtl_2", "1e8_Prandtl_5e-1")


def _plan(src, out, task, workers, host, include_pilot=False):
    old = src/(task+".source.json")
    previous = json.loads(old.read_bytes())
    if previous["task"] != task:
        raise ValueError("wrong input metadata")
    folder = out/("raw_"+task)
    folder.mkdir(exist_ok=True, parents=True)
    used = {k for split in grid.PARTS for k in previous["splits"][split]["ranges_sha256"]}
    if task == "CFD":
        source, _ = grid._cfd(folder, (0, 0, 0))
        ids = sorted(range(10000), key=lambda i: grid._sha(f"grid-v1|CFD|{i}".encode()))
        if used != {f"CFD-{i:05d}" for i in ids[:1152]}:
            raise ValueError("unexpected previous CFD trajectory set")
        candidates = {}
        first = 1152
        for split, n in zip(grid.PARTS, COUNTS[task]):
            candidates[split] = [(grid.CFD, grid.SIZE, source["offset"]+(21*i+10)*65536,
                                  (128,128), f"CFD-{i:05d}") for i in ids[first:first+n]]
            first += n
        files = {"CFD": dict(url=grid.CFD, bytes=grid.SIZE, shape=source["layout"],
                             offset=source["offset"])}
    else:
        for url, obj in previous["source"]["files"].items():
            sub, name = url.rsplit("/",2)[1:]
            filename = sub+"-"+Path(name).stem+".header"
            path = src/("raw_"+task)/filename
            if path.is_file() and panels.digest(path) == obj["header_sha256"]:
                grid._save(folder/filename, path.read_bytes())
                grid._save((folder/filename).with_suffix(".sha256"),obj["header_sha256"].encode())
        skip = (256, 64, 128)
        counts = tuple(a+b for a,b in zip(skip,COUNTS[task]))
        if task=="RB" and not include_pilot:
            counts = (512, 144, 175)
        source, jobs = grid._well(task,folder,counts,host,workers)
        if source["revision"] != previous["source"]["revision"]:
            raise ValueError("changed source revision")
        candidates = {}
        for split, first, count in zip(grid.PARTS,skip,COUNTS[task]):
            if set(previous["splits"][split]["ranges_sha256"]) != {j[-1] for j in jobs[split][:first]}:
                raise ValueError("unexpected previous Well trajectory set")
            extra = jobs[split][first:]
            if task=="RB" and not include_pilot:
                excluded = PILOT+EARLY_TEST if split=="test" else PILOT
                extra = [j for j in extra if j[-1].rsplit("-",1)[0].split("Rayleigh_")[-1] not in excluded]
            candidates[split] = extra[:count]
        files = {}
        for url, obj in source["files"].items():
            sub,name = url.rsplit("/",2)[1:]
            files[task+"-"+sub+"-"+Path(name).stem] = dict(obj, url=url)
    keys = [j[-1] for jobs in candidates.values() for j in jobs]
    if len(set(keys)) != sum(COUNTS[task]) or len(keys)!=len(set(keys)) or used.intersection(keys):
        raise ValueError("overlapping or missing trajectories")
    meta = dict(task=task, observed_frames=FRAMES[task][:3], target_frame=FRAMES[task][-1],
                observed_field=source["field"], target_field=source["field"], component=None,
                exclusion_manifest=panels.digest(old), files=files, splits={},
                excluded_early_conditions=list(PILOT) if task=="RB" and not include_pilot else [],
                additional_test_exclusions=list(EARLY_TEST) if task=="RB" and not include_pilot else [],
                source_url=source.get("repository",source.get("url")), revision=source.get("revision"),
                pooling="index-space cell means, central half of both axes masked before averaging")
    return meta, candidates


def _exterior(job, task, folder):
    url, total, anchor, shape, group = job
    size = int(np.prod(shape))*4
    frames = FRAMES[task][:3]
    start = anchor-frames[-1]*size
    plan = [(frames[0],3)] if task=="CFD" else [(i,1) for i in frames]
    parts, pins = [], []
    for t, count in plan:
        offset = start+t*size
        if offset<0 or offset+count*size>total:
            raise ValueError("invalid input range")
        raw = grid._range(url,offset,count*size,total,folder/f"{group}-{t}.bin")
        parts.append(np.frombuffer(raw,dtype="<f4").reshape(count,*shape))
        pins.append(grid._sha(raw))
    values = crossfield._exterior(np.concatenate(parts)).astype("f4")
    if values.shape != (3,20,20) or values[:,panels.CORE].any():
        raise ValueError("unmasked interior")
    return values,pins


def _write(path, x, y, groups):
    if (x.shape != (len(groups),3,20,20) or y.shape != (len(groups),100)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or x[:,:,panels.CORE].any() or len(set(groups)) != len(groups)):
        raise ValueError("invalid trajectory panel")
    b = BytesIO()
    np.savez(b,x=x.astype("f4"), y=y.astype("f4"), group=np.asarray(groups,dtype=str))
    raw = b.getvalue()
    if path.exists():
        if path.is_symlink() or panels.digest(path)!=grid._sha(raw):
            raise ValueError("different export already exists "+path.name)
    else:
        grid._save(path,raw)
    return grid._sha(raw)


def _velocity(out):
    import h5py
    src = out/"RB.source.json"
    meta = json.loads(src.read_bytes())
    reference = meta.pop("splits")
    meta.update(task="RBv", target_frame=100, target_field="t1_fields/velocity",
                component=1, exterior_manifest=panels.digest(src), splits={})
    jobs = {}
    for key, obj in meta["files"].items():
        raw = (out/"raw_RB"/(key[3:]+".header")).read_bytes()
        if grid._sha(raw)!=obj["header_sha256"]:
            raise ValueError("RB header mismatch")
        with h5py.File(grid._Header(raw,obj["bytes"]),"r") as h:
            v = h[meta["target_field"]]
            if (list(v.shape)!=obj["shape"]+[2] or v.chunks is not None
                    or v.dtype!=np.dtype("<f4") or v.id.get_offset() is None
                    or h["dimensions/x"].shape[-1]!=512 or h["dimensions/y"].shape[-1]!=128):
                raise ValueError("unexpected velocity dataset")
            obj.update(shape=list(v.shape),offset=int(v.id.get_offset()))
    for split in grid.PARTS:
        p = out/f"RB.{split}.npz"
        if panels.digest(p)!=reference[split]["sha256"]:
            raise ValueError("inconsistent buoyancy cache")
        with np.load(p,allow_pickle=False) as z:
            jobs[split] = [(x,reference[split]["ranges"][g]["observations"],g)
                           for x,g in zip(z["x"],z["group"].tolist())]
    return meta,jobs


def _reuse(folder,cache):
    """Only copy verified ranges, ignoring partial or unfinished downloads."""
    if not cache.is_dir() or cache.resolve()==folder.resolve():
        return
    for f in cache.rglob("*.bin"):
        h=f.with_suffix(".sha256")
        if not h.is_file() or h.is_symlink() or f.is_symlink():
            continue
        dest=folder/f.relative_to(cache)
        if dest.exists():
            continue
        raw=f.read_bytes()
        pin=hashlib.sha256(raw).hexdigest()
        if h.read_text()!=pin:
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        grid._save(dest,raw)
        grid._save(dest.with_suffix(".sha256"),pin.encode())


def compile_task(src,out,task,workers=8,host="huggingface.co",include_pilot=False,reuse=None):
    src,out = Path(src),Path(out)
    meta,jobs = _velocity(out) if task=="RBv" else _plan(src,out,task,workers,host,include_pilot)
    if task=="RBv" and not include_pilot and (meta.get("excluded_early_conditions")!=list(PILOT)
            or meta.get("additional_test_exclusions")!=list(EARLY_TEST)):
        raise ValueError("build the new RB panel first in a separate directory")
    folder = out/("raw_"+task)
    if reuse:
        _reuse(folder,Path(reuse)/("raw_"+task))
    target = folder/"targets"
    target.mkdir(parents=True,exist_ok=True)
    def sample(job):
        g = job[-1]
        x,pins = job[:2] if task=="RBv" else _exterior(job,task,folder)
        y,ypin = crossfield._target(meta,g,target)
        return g,x,y,dict(observations=pins,target=ypin)
    for split in grid.PARTS:
        rows = []
        with ThreadPoolExecutor(workers) as pool:
            for i,result in enumerate(pool.map(sample,jobs[split]),1):
                rows.append(result)
                if i%16==0:
                    print(task,split,i,len(jobs[split]),flush=True)
                if split=="train" and i==64:
                    g,x,y,_ = zip(*rows)
                    _write(out/f"{task}.pilot.npz",np.stack(x),np.stack(y),g)
        g,x,y,pins = zip(*rows)
        digest = _write(out/f"{task}.{split}.npz",np.stack(x),np.stack(y),g)
        meta["splits"][split] = dict(count=len(g),sha256=digest,ranges=dict(zip(g,pins)))
        print(task,split,"saved",len(g),digest,flush=True)
    grid._save(out/(task+".source.json"),(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode())
    print(task,"complete",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--tasks",nargs="+",choices=tuple(FRAMES),default=list(FRAMES))
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--host",choices=("huggingface.co","hf-mirror.com"),default="huggingface.co")
    p.add_argument("--include-pilot",action="store_true",help="historical development plan only")
    p.add_argument("--reuse",type=Path,help="previous chronos output with verified raw caches")
    a = p.parse_args()
    if not 1<=a.workers<=32 or a.src.resolve()==a.out.resolve():
        p.error("use separate directories and 1..32 workers")
    for task in a.tasks:
        compile_task(a.src,a.out,task,a.workers,a.host,a.include_pilot,a.reuse)
