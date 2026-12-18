"""Pinned official test panel of The Well active matter, scalar concentration.

python -B -m candidate.active RAW PUBLIC
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import time

import h5py
import numpy as np
import requests
from urllib3.exceptions import HTTPError

from evolve import panel
from ident import public_grid as grid, panels

REV = "dc3e9135a75b4e5a0d979086219fc97fe668f7a3"
REPO = "polymathic-ai/active_matter"
ROOT = "https://huggingface.co"
FIELD = "t0_fields/concentration"
SHAPE = (81, 256, 256)
START = SHAPE[0] // 4
FRAME = 256 * 256 * 4
NAME = "Active.test.npz"


def inventory(split):
    if split not in ("test", "train"):
        raise ValueError(split)
    url = f"{ROOT}/api/datasets/{REPO}/tree/{REV}/data/{split}"
    for k in range(5):
        try:
            r = requests.get(url, timeout=(8, 20))
            r.raise_for_status()
            rows = sorted(r.json(), key=lambda e:e["path"])
            if split=="test" and len(rows)!=21:
                raise ValueError("incomplete test inventory")
            return rows
        except (requests.RequestException,ValueError):
            if k==4:
                raise
            time.sleep(1+k)


def project(raw):
    if len(raw)!=7*FRAME:
        raise ValueError("wrong range length")
    z = np.frombuffer(raw, dtype="<f4").reshape(7,256,256)
    if not np.isfinite(z).all():
        raise ValueError("non-finite trajectory")
    x = z[:5].copy()
    x[:,64:192,64:192] = 0.
    x = panels.coarsen(x).astype("f4")
    y = panels.coarsen(z[5:])[:,panels.CORE].astype("f4")
    if x[:,panels.CORE].any() or not np.isfinite(y).all():
        raise ValueError("invalid mask or target")
    return x,y


def get(row, cache, pilot=False):
    filename = row["path"]
    split = "train" if pilot else "test"
    match = re.fullmatch(f"data/{split}/active_matter_L_10[.]0_zeta_([0-9]+[.]0)_alpha_(-[0-9]+[.]0)[.]hdf5", filename)
    if not match:
        raise ValueError(filename)
    group = "Active-"+split+"-"+Path(filename).stem
    total = int(row["size"])
    url = f"{ROOT}/datasets/{REPO}/resolve/{REV}/{filename}"
    def grab(start, size, key):
        for k in range(3):
            try:
                return grid._range(url,start,size,total,cache/(key+".bin"))
            except HTTPError:
                if k==2:
                    raise
                time.sleep(1+k)
    header = grab(0,65536,group+"-header")
    with h5py.File(grid._Header(header,total),"r") as h:
        ds = h[FIELD]
        if (ds.shape[1:]!=SHAPE or ds.dtype!=np.dtype("<f4") or ds.chunks is not None
                or ds.id.get_offset() is None or not 1<=ds.shape[0]<=5):
            raise ValueError("wrong data layout")
        offset = int(ds.id.get_offset())
        shape = list(ds.shape)
    meta = dict(path=filename, bytes=total, advertised_sha256=row["lfs"]["oid"],
                zeta=float(match[1]), alpha=float(match[2]), shape=shape,
                offset=offset, header_sha256=grid._sha(header), trajectories={})
    records=[]
    for i in range(1 if pilot else shape[0]):
        name = group+f"-{i:03d}"
        pos = offset+(SHAPE[0]*i+START)*FRAME
        raw = grab(pos,7*FRAME,name)
        x,y = project(raw)
        meta["trajectories"][name] = dict(index=i, start=pos, size=len(raw), sha256=grid._sha(raw))
        records.append((name,group,x,y))
    print(group,len(records),flush=True)
    return group, meta, records


def write(path, data):
    if path.exists() and path.read_bytes()!=data:
        raise ValueError("conflicting output "+path.name)
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)


def save(path, **arrays):
    f = io.BytesIO()
    np.savez(f, **arrays)
    write(path,f.getvalue())
    return hashlib.sha256(f.getvalue()).hexdigest()


def compile_panel(raw, public, workers=8):
    if raw.resolve()==public.resolve() or not 1<=workers<=16:
        raise ValueError("use separate archive directories and 1 to 16 workers")
    cache=raw/"cache"
    cache.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)
    rows=inventory("test")
    pilot=inventory("train")[0]
    with ThreadPoolExecutor(workers) as pool:
        p=pool.submit(get,pilot,cache,True)
        data=list(pool.map(lambda r:get(r,cache),rows))
        _,pmeta,probe=p.result()
    _,_,px,py=probe[0]
    vals=px[:,panel.MASK].astype(float)
    check=dict(pilot=pmeta,observed_std=float(vals.std()),
               observed_change_rms=float(np.sqrt(np.mean(np.diff(vals,axis=0)**2))),
               hidden_change_rms=float(np.sqrt(np.mean(np.diff(py.astype(float),axis=0)**2))))
    check["near_constant_pilot"]=bool(min(check[k] for k in ("observed_std","observed_change_rms","hidden_change_rms")) < 10*np.finfo("f4").eps)
    names,blocks,x,y=zip(*(v for _,_,part in data for v in part))
    files={k:m for k,m,_ in data}
    pins={g:a["sha256"] for m in files.values() for g,a in m["trajectories"].items()}
    if (len(set(names))!=26 or len(set(blocks))!=21 or len(set(pins.values()))!=len(names)
            or len(set(names))!=len(names) or set(names)!=set(pins)):
        raise ValueError("duplicate or missing official examples")
    x,y=np.stack(x),np.stack(y)
    rawpin=save(raw/NAME, x=x,y=y,group=np.asarray(names))
    pubpin=save(public/NAME,readings=x[:,:,panel.MASK])
    meta=dict(task="Active",revision=REV,source_url=f"{ROOT}/datasets/{REPO}",
              test_partition="official test",observed_field=FIELD,target_field=FIELD,
              observed_frames=list(range(START,START+5)),target_frames=[START+5,START+6],
              files=files,blocks=list(blocks),block_count=len(set(blocks)),
              splits=dict(test=dict(count=len(names),sha256=rawpin,ranges=pins)),
              integrity=check,public_sha256=pubpin,checksum_scope="selected ranges and headers only")
    write(raw/"Active.source.json",(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode())
    write(public/"manifest.json",(json.dumps({NAME:[rawpin,pubpin]},indent=2)+"\n").encode())
    print("Active",len(names),len(set(blocks)),rawpin,pubpin,check["near_constant_pilot"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("public",type=Path)
    p.add_argument("--workers",type=int,default=8)
    compile_panel(**vars(p.parse_args()))
