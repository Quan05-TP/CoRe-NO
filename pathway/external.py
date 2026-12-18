"""Acoustic scattering in unseen maze geometries from The Well.

python -B -m pathway.external RAW PUBLIC --workers 8

Source https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze
The Well, Polymathic AI, CC BY 4.0. This custom sparse forecast uses the
official test split only. No density, sound speed, velocity, or maze layout
is exposed. File chunks are storage units, not physical parameter groups.
The HDF5 pressure arrays have 202 entries on the time axis. We use indices
50 through 54 for readings and 55 and 56 for held-out responses.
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


TASK = "Maze"
REPO = "polymathic-ai/acoustic_scattering_maze"
REV = "8df383a3223f40f7ce66fe77b4ff4d7006dbc272"
PREFIX = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/test/acoustic_scattering_maze_"
FIELD = "t0_fields/pressure"
GROUPS = ("chunk_18", "chunk_19")
SHAPE = (100, 202, 256, 256)
SIZE = 15980298240
OFFSET = 50331648
FIRST = SHAPE[1] // 4
FRAME = SHAPE[2]*SHAPE[3]*4
N = 64


def plan():
    """Hash the immutable indices before looking at any trajectory."""
    def key(name):
        return digest(("maze-h8-v1|"+name).encode())
    order = sorted(GROUPS, key=key)
    slots = {g: sorted(range(SHAPE[0]), key=lambda i:key(f"{g}-{i:03d}")) for g in order}
    return [(g, slots[g][j]) for j in range(SHAPE[0]) for g in order][:N]


def _read(g, start, size):
    end = start+size-1
    for attempt in range(9):
        try:
            headers = {"Range":f"bytes={start}-{end}", "Accept-Encoding":"identity"}
            with requests.get(PREFIX+g+".hdf5", headers=headers, stream=True, timeout=(12,45)) as r:
                if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("incorrect range")
                bits = r.raw.read(size+1)
            if len(bits)!=size:
                raise ValueError("partial response")
            return bits
        except (requests.RequestException, HTTPError, OSError, ValueError):
            if attempt==8:
                raise RuntimeError(f"missing Maze range {g} at {start}") from None
            time.sleep(min(8,2**attempt))


def header(g):
    bits = _read(g,0,65536)
    with h5py.File(_Header(bits,SIZE),"r") as h:
        v = h[FIELD]
        if (v.shape != SHAPE or v.chunks is not None or v.dtype!=np.dtype("<f4")
                or v.compression is not None or v.id.get_offset()!=OFFSET):
            raise ValueError("pressure layout "+g)
    return dict(url=PREFIX+g+".hdf5",bytes=SIZE,header_sha256=digest(bits),
                dtype="<f4",offset=OFFSET,shape=list(SHAPE))


def project(frames):
    if frames.shape!=(7,*SHAPE[2:]) or not np.isfinite(frames).all():
        raise ValueError("expected exactly seven finite pressure fields")
    x = crossfield._exterior(frames[:5]).astype("f4")
    y = panels.coarsen(frames[5:])[:,panels.CORE].astype("f4")
    if x[:,panels.CORE].any() or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("invalid projected fields")
    return x,y


def sample(pair):
    g,i = pair
    if g not in GROUPS or not 0<=i<SHAPE[0]:
        raise ValueError("trajectory index outside official test split")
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
              selection="maze-h8-v1 stratified SHA-256 round robin across two file chunks",
              block_count=len(set(blocks.values())),block_type="file chunk only",
              public_sha256=ppin,splits=dict(test=test),
              checksum_scope="HDF5 metadata prefix and individual 7-frame pressure ranges")
    _save(raw/(TASK+".source.json"),(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode())
    _save(public/"manifest.json",(json.dumps({name:[rpin,ppin]},indent=2)+"\n").encode())
    print(TASK,N,meta["block_count"],rpin,ppin)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("public",type=Path)
    p.add_argument("--workers",type=int,default=8)
    compile_panel(**vars(p.parse_args()))
