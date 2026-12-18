"""Fixed Shear transfer panel from The Well. Fetch only tracer, never pressure.

python -B -m subspace.external RAW PUBLIC --workers 8

Source https://huggingface.co/datasets/polymathic-ai/shear_flow
The Well, Polymathic AI, CC BY 4.0. This task uses area means and a sparse
mask with a forecast window, independent of the official evaluation task.

The pinned v1.0 dataset card reports that roughly 80% of the validation and
test trajectories also occur in its own training partition. Use this panel
only with models and priors developed without any Shear examples. Fetch just
the test partition and check the uniqueness of every sampled seven-frame
window and its projected public trace. This does not establish independent
initial conditions across parameter settings or disjoint official splits.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import h5py
import numpy as np
import requests
from urllib3.exceptions import HTTPError

from candidate.gray import digest, _save, _npz
from evolve import panel
from ident import crossfield, panels
from ident.public_grid import _Header


TASK = "Shear"
REPO = "polymathic-ai/shear_flow"
REV = "1bca59aef4f2167f1d07d875ace6ea8c646d7cce"
PREFIX = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/test/shear_flow_"
FIELD = "t0_fields/tracer"
GROUPS = tuple(f"Reynolds_{re}_Schmidt_{sc}"
               for re in ("1e4","1e5","5e4","5e5")
               for sc in ("1e-1","1e0","1e1","2e-1","2e0","5e-1","5e0"))
SHAPE = (4, 200, 256, 512)
SIZE = 1694498816
OFFSET = 436207616
FIRST = SHAPE[1] // 4
FRAME = SHAPE[2]*SHAPE[3]*4
N = 64


def plan():
    """Hash the immutable indices before looking at any trajectory."""
    def key(name):
        return digest(("shear-h7-v1|"+name).encode())
    order = sorted(GROUPS, key=key)
    slots = {g: sorted(range(SHAPE[0]), key=lambda i:key(f"{g}-{i:03d}")) for g in order}
    return [(g, slots[g][j]) for j in range(SHAPE[0]) for g in order][:N]


def _read(g, start, size):
    url = PREFIX+g+".hdf5"
    end = start+size-1
    for attempt in range(8):
        try:
            headers = {"Range":f"bytes={start}-{end}", "Accept-Encoding":"identity"}
            with requests.get(url, headers=headers, stream=True, timeout=(12,45)) as r:
                if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("incorrect range")
                bits = r.raw.read(size+1)
            if len(bits)!=size:
                raise ValueError("partial response")
            return bits
        except (requests.RequestException, HTTPError, OSError, ValueError):
            if attempt==7:
                raise RuntimeError(f"missing Shear range {g} at {start}") from None
            time.sleep(min(8,2**attempt))


def header(g):
    bits = _read(g,0,65536)
    with h5py.File(_Header(bits,SIZE),"r") as h:
        v = h[FIELD]
        if (v.shape != SHAPE or v.chunks is not None or v.dtype!=np.dtype("<f4")
                or v.compression is not None or v.id.get_offset()!=OFFSET):
            raise ValueError("tracer layout "+g)
    return dict(url=PREFIX+g+".hdf5",bytes=SIZE,header_sha256=digest(bits),
                dtype="<f4",offset=OFFSET,shape=list(SHAPE))


def project(frames):
    if frames.shape!=(7,*SHAPE[2:]) or not np.isfinite(frames).all():
        raise ValueError("expected exactly seven finite tracer fields")
    x = crossfield._exterior(frames[:5]).astype("f4")
    y = panels.coarsen(frames[5:])[:,panels.CORE].astype("f4")
    if x[:,panels.CORE].any() or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("invalid projected fields")
    return x,y


def sample(pair):
    g,i = pair
    start = OFFSET + (i*SHAPE[1]+FIRST)*FRAME
    data = _read(g,start,7*FRAME)
    x,y = project(np.frombuffer(data,dtype="<f4").reshape(7,*SHAPE[2:]))
    return x,y,digest(data),start


def compile_panel(raw,public,workers=8):
    a,b=raw.resolve(),public.resolve()
    if a==b or a in b.parents or b in a.parents or not 1<=workers<=16:
        raise ValueError("separate outputs and 1 to 16 workers required")
    raw.mkdir(exist_ok=True,parents=True)
    public.mkdir(exist_ok=True,parents=True)
    pairs=plan()
    with ThreadPoolExecutor(workers) as pool:
        files=dict(zip(GROUPS,pool.map(header,GROUPS)))
        print(TASK,"headers",len(files),flush=True)
        rows=[]
        for i,row in enumerate(pool.map(sample,pairs),1):
            rows.append(row)
            if i%8==0:
                print(TASK,"windows",i,flush=True)
    fields,targets,pins,starts=zip(*rows)
    ids=[f"{TASK}-test-{g}-{i:03d}" for g,i in pairs]
    x,y=np.stack(fields),np.stack(targets)
    traces=x[:,:,panel.MASK]
    if (len(set(ids))!=N or len(set(pins))!=N or
            len({digest(t.tobytes()) for t in traces})!=N):
        raise ValueError("duplicate indices, native ranges or public traces")
    blocks={label:g for label,(g,_) in zip(ids,pairs)}
    name=TASK+".test.npz"
    rpin=_npz(raw/name,x=x,y=y,group=np.asarray(ids))
    ppin=_npz(public/name,readings=traces)
    test=dict(count=N,sha256=rpin,ranges=dict(zip(ids,pins)),groups=blocks,
              offsets=dict(zip(ids,starts)),range_length=7*FRAME)
    meta=dict(task=TASK,repo=REPO,revision=REV,test_partition="official test",
              license="CC BY 4.0",files=files,observed_field=FIELD,target_field=FIELD,
              zero_based=True,observed_frames=list(range(FIRST,FIRST+5)),
              target_frames=[FIRST+5,FIRST+6],sites=np.argwhere(panel.MASK).tolist(),
              pooling="zero native center before pooling observations in disjoint cells",
              selection="shear-h7-v1 stratified SHA-256 round robin across Reynolds and Schmidt pairs",
              block_count=len(set(blocks.values())),public_sha256=ppin,splits=dict(test=test),
              checksum_scope="HDF5 metadata prefix and individual 7-frame tracer ranges")
    _save(raw/(TASK+".source.json"),(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode())
    _save(public/"manifest.json",(json.dumps({name:[rpin,ppin]},indent=2)+"\n").encode())
    print(TASK,N,meta["block_count"],rpin,ppin)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("public",type=Path)
    p.add_argument("--workers",type=int,default=8)
    compile_panel(**vars(p.parse_args()))
