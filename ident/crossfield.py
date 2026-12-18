"""Different targets for previously selected public trajectories.

python -B -m ident.crossfield external CROSS --tasks RBv WaveNext FlowNext --workers 8

Only the middle half of the new frame's first spatial axis is fetched.
The second axis is cropped immediately. The model sees the old exterior
only. Never point training code at the raw range or scoring directories.

The Well defines u=(u_x,u_y), vertical y, Chebyshev nodes along y.
https://polymathic-ai.org/the_well/datasets/rayleigh_benard/
The mask and pooling operate in grid-index space, not physical area.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import panels, public_grid as grid


TASKS = {"RBv": ("RB", 100, "t1_fields/velocity", 1),
         "WaveNext": ("Acoustic", 60, "t0_fields/pressure", None),
         "FlowNext": ("CFD", 13, "pressure", None)}


def _metadata(src, out, task, workers):
    root, frame, field, component = TASKS[task]
    path = src/(root+".source.json")
    m = json.loads(path.read_text(encoding="utf8"))
    s = m["source"]
    if m["task"] != root:
        raise ValueError("source metadata mismatch")
    if root == "CFD":
        if (s["url"],s["bytes"],s["offset"],s["frame"],s["field"],s["layout"]) != (
                grid.CFD, grid.SIZE, 13762562048, 10, "pressure", [10000,21,128,128]):
            raise ValueError("CFD layout changed")
        files = {"CFD":dict(url=s["url"],bytes=s["bytes"],shape=s["layout"],offset=s["offset"])}
    else:
        repo, revision, original, initial, shape = grid.WELL[root]
        if (s["revision"],s["field"],s["frame"]) != (revision,"t0_fields/"+original,initial):
            raise ValueError("Well source mismatch")
        def inspect(item):
            url, meta = item
            host = url.split("/")[2]
            if host not in ("hf-mirror.com","huggingface.co") or not url.startswith(
                    f"https://{host}/datasets/polymathic-ai/{repo}/resolve/{revision}/data/"):
                raise ValueError("unexpected Well revision URL")
            sub, name = url.rsplit("/",2)[1:]
            stem = sub+"-"+Path(name).stem
            a = dict(meta,url=url)
            if tuple(a["shape"][2:]) != shape or frame >= a["shape"][1]:
                raise ValueError("frame not available")
            if root == "RB":
                import h5py
                hp = src/"raw_RB"/(stem+".header")
                if hp.is_file():
                    raw = hp.read_bytes()
                    if grid._sha(raw) != meta["header_sha256"]:
                        raise ValueError("RB header digest mismatch")
                else:
                    raw = grid._range(url,0,65536,a["bytes"],out/(stem+".header"),meta["header_sha256"])
                with h5py.File(grid._Header(raw,a["bytes"]),"r") as h:
                    v = h[field]
                    if (list(v.shape) != a["shape"]+[2] or v.dtype != np.dtype("<f4")
                            or v.chunks is not None or v.id.get_offset() is None
                            or h["dimensions/x"].shape[-1] != shape[0]
                            or h["dimensions/y"].shape[-1] != shape[1]):
                        raise ValueError("RB velocity components or coordinates changed")
                    a.update(shape=list(v.shape),offset=int(v.id.get_offset()))
            return root+"-"+stem,a
        with ThreadPoolExecutor(workers) as pool:
            files = dict(pool.map(inspect,s["files"].items()))
    return m, dict(task=task, source=root, source_sha256=panels.digest(path), files=files,
                   observed_field=s["field"], observed_frame=s["frame"], target_field=field,
                   target_frame=frame, component=component, splits={},
                   protocol="reuse original splits, groups and order, index-space pooling",
                   coordinates="x uniform, y Chebyshev, velocity[...,1] vertical"
                   if root=="RB" else "native index axes")


def _range_plan(meta, group):
    stem, idx = group.rsplit("-",1)
    f = meta["files"][stem]
    n, times, h, w, *channels = f["shape"]
    frame, i = meta["target_frame"], int(idx)
    if not (0 <= i < n and 0 <= frame < times and h%4 == w%4 == 0):
        raise ValueError("invalid target frame or trajectory")
    width = w*4*(channels[0] if channels else 1)
    start = f["offset"] + ((i*times+frame)*h+h//4)*width
    size = h//2*width
    if start+size > f["bytes"]:
        raise ValueError("range beyond file")
    return f["url"], start, size, f["bytes"], (h//2,w,*channels)


def _target(meta, group, folder):
    url,start,size,total,shape = _range_plan(meta,group)
    raw = grid._range(url,start,size,total,folder/(group+".bin"))
    v = np.frombuffer(raw,dtype="<f4").reshape(shape)
    if meta["component"] is not None:
        v = v[...,meta["component"]]
    h,w = v.shape
    # Match panels.coarsen's rounding, including exact half-integer ties.
    z = np.zeros((1,2*h,w),dtype="f4")
    z[0,h//2:3*h//2,w//4:3*w//4] = v[:,w//4:3*w//4]
    return panels.coarsen(z)[0,panels.CORE],grid._sha(raw)


def _exterior(field):
    n,h,w = field.shape
    z = field.copy()
    z[:,h//4:3*h//4,w//4:3*w//4] = 0.
    return panels.coarsen(z)


def _save_checked(path, **fields):
    if not path.exists():
        panels.save(path,**fields)
        return
    candidate = BytesIO()
    np.savez(candidate,**fields)
    if path.is_symlink() or panels.digest(path)!=grid._sha(candidate.getvalue()):
        raise ValueError("inconsistent existing panel "+path.name)


def pack(out, task, split, group, exterior, center, moments=None):
    """Write runner-compatible fields, training-only moments and isolated labels."""
    out = Path(out)
    if (split not in panels.SPLITS or exterior.shape != (len(group),20,20)
            or center.shape != (len(group),100) or not np.isfinite(center).all()
            or not np.isfinite(exterior[:,~panels.CORE]).all()):
        raise ValueError("nonfinite or malformed split")
    if split=="train":
        mean = exterior.mean(0)
        mean[panels.CORE] = center.mean(0)
        scale = float(center.var(0).mean()**.5)
        xscales = {}
        for layout in ("dense","sparse"):
            observed = exterior[:,panels.sensor(layout)]
            xscales[layout] = float(observed.var(0).mean()**.5)
        if not all(np.isfinite(s) and s>0 for s in [scale,*xscales.values()]):
            raise ValueError("constant training signal")
        moments = mean,scale,xscales
    mean,scale,xscales = moments
    for layout in ("dense","sparse"):
        x = panels.inputs(exterior,mean,xscales[layout],layout)
        data = dict(x=x,group=group)
        if split == "train":
            mu = np.where(panels.CORE|panels.sensor(layout),mean,0.)
            data.update(mean=mu.astype("f4"),scale=np.float64(scale))
        if split != "test":
            data["y"] = ((center-mean[panels.CORE])/scale).astype("f4")
        _save_checked(out/layout/f"{task}.{split}.npz",**data)
    if split=="test":
        _save_checked(out/"labels"/(task+".npz"),group=group,y=center.astype("f4"))
    return moments


def compile_task(src,out,task,workers=8):
    src,out = Path(src),Path(out)
    folder = out/("raw_"+task)
    folder.mkdir(parents=True,exist_ok=True)
    original, meta = _metadata(src,folder,task,workers)
    seen = set()
    moments = None
    for split in panels.SPLITS:
        path = src/f"{meta['source']}.{split}.npz"
        info = original["splits"][split]
        if panels.digest(path) != info["sha256"]:
            raise ValueError("unmatched input digest "+path.name)
        with np.load(path,allow_pickle=False) as data:
            group = data["group"]
            if (group.shape != (info["count"],) or group.dtype.kind!="U"
                    or set(group) != set(info["ranges_sha256"]) or len(set(group)) != len(group)
                    or seen.intersection(group)):
                raise ValueError("missing or reused input trajectory")
            seen.update(group)
            exterior = _exterior(data["field"])
        results = []
        with ThreadPoolExecutor(workers) as pool:
            for i,item in enumerate(pool.map(lambda g:_target(meta,g,folder),group),1):
                results.append(item)
                if i%32==0:
                    print(task,split,i,len(group),flush=True)
        centers, pins = zip(*results)
        moments = pack(out,task,split,group,exterior,np.stack(centers),moments)
        meta["splits"][split] = dict(input_sha256=info["sha256"],count=len(group),
                                    ranges_sha256=dict(zip(group,pins)),
                                    panels={l:panels.digest(out/l/f"{task}.{split}.npz")
                                            for l in ("dense","sparse")})
        print(task,split,"packed",len(group),flush=True)
    meta.update(x_scales=moments[2], y_scale=moments[1],
                label_sha256=panels.digest(out/"labels"/(task+".npz")))
    grid._save(out/(task+".source.json"),(json.dumps(meta,indent=2,sort_keys=True)+"\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--tasks",nargs="+",choices=tuple(TASKS),default=tuple(TASKS))
    parser.add_argument("--workers",type=int,default=8)
    a = parser.parse_args()
    if not 1 <= a.workers <= 32 or a.src.resolve()==a.out.resolve():
        parser.error("expected separate output directory and 1..32 workers")
    for task in a.tasks:
        compile_task(a.src,a.out,task,a.workers)


if __name__=="__main__":
    main()
