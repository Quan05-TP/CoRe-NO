"""The Well Gray–Scott test-only transfer panel. No queries are used for fitting.

python -B -m candidate.gray RAW PUBLIC --workers 8

Read just the HDF5 headers and contiguous B slices. The full dataset and
model weights are unnecessary. PUBLIC contains only one array of readings.
The source ledger belongs with the labels in RAW.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import time

import h5py
import numpy as np
import requests

from evolve import panel
from ident import panels, crossfield


REPO = "polymathic-ai/gray_scott_reaction_diffusion"
REV = "913ef5679d5c4b4ccd6fcd52c055509dfbf190f9"
PREFIX = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/test/gray_scott_reaction_diffusion_"
GROUPS = ("bubbles_F_0.098_k_0.057", "gliders_F_0.014_k_0.054",
          "maze_F_0.029_k_0.057", "spirals_F_0.018_k_0.051",
          "spots_F_0.03_k_0.062", "worms_F_0.058_k_0.065")
SHAPE = (20, 1001, 128, 128)
SIZE = 2650800128
OFFSET = 1333788672
FRAME = SHAPE[2]*SHAPE[3]*4
FIRST = SHAPE[1]//4
FIELD = "t0_fields/B"
N = 64


def digest(bits):
    return sha256(bits).hexdigest()


def plan(count=N):
    """Round robin across six parameter groups, hash order within groups."""
    def key(name):
        return digest(("candidate-gray-v1|"+name).encode())
    order = sorted(GROUPS, key=key)
    choices = {g:sorted(range(SHAPE[0]), key=lambda i:key(f"{g}-{i:03d}")) for g in order}
    return [(g, choices[g][j]) for j in range(SHAPE[0]) for g in order][:count]


def _read(group, start, size):
    end = start + size - 1
    url = PREFIX + group + ".hdf5"
    for i in range(8):
        try:
            with requests.get(url, headers={"Range":f"bytes={start}-{end}", "Accept-Encoding":"identity"},
                              stream=True, timeout=(10,40)) as r:
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("server did not return the pinned byte interval")
                data = r.raw.read(size+1)
            if len(data) != size:
                raise ValueError("truncated byte interval")
            return data
        except (OSError, ValueError, requests.RequestException, requests.packages.urllib3.exceptions.HTTPError):
            if i == 7:
                raise RuntimeError(f"missing range {group} at {start}") from None
            time.sleep(min(8,2**i))


class _Header(io.BytesIO):
    """HDF5 checks the logical EOF even for reading contiguous-array metadata."""
    def seek(self, offset, whence=0):
        if whence == 2:
            return super().seek(SIZE+offset,0)
        return super().seek(offset,whence)


def _header(group):
    data = _read(group,0,65536)
    with h5py.File(_Header(data),"r") as f:
        v = f[FIELD]
        if (v.shape != SHAPE or v.dtype != np.dtype("<f4") or v.chunks is not None
                or v.compression is not None or v.id.get_offset() != OFFSET):
            raise ValueError("changed B field layout")
    return dict(url=PREFIX+group+".hdf5", shape=list(SHAPE), dtype="<f4",
                offset=OFFSET, bytes=SIZE, header_sha256=digest(data))


def _project(frames):
    if frames.shape != (7,128,128) or not np.isfinite(frames).all():
        raise ValueError("expected seven finite frames")
    # Clear [32,96) × [32,96) before pooling the first five frames.
    # Cells 5 and 15 start precisely at native indices 32 and 96.
    x = crossfield._exterior(frames[:5]).astype("f4")
    y = panels.coarsen(frames[5:])[:,panels.CORE].astype("f4")
    if x[:,panels.CORE].any() or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid masked archive")
    return x,y


def _sample(pair):
    group,i = pair
    start = OFFSET + (i*SHAPE[1]+FIRST)*FRAME
    data = _read(group,start,7*FRAME)
    x,y = _project(np.frombuffer(data,"<f4").reshape(7,128,128))
    return x,y,digest(data),start


def _save(path,bits):
    if path.is_symlink():
        raise ValueError("linked destination")
    if path.exists():
        if path.read_bytes() != bits:
            raise ValueError("different existing artifact "+path.name)
    else:
        with path.open("xb") as f:
            f.write(bits)
    return digest(bits)


def _npz(path,**fields):
    packet = io.BytesIO()
    np.savez(packet,**fields)
    return _save(path,packet.getvalue())


def compile_panel(raw,public,workers=8):
    if not 1 <= workers <= 16 or raw.resolve()==public.resolve():
        raise ValueError("separate output folders and 1 to 16 workers required")
    raw.mkdir(parents=True,exist_ok=True)
    public.mkdir(parents=True,exist_ok=True)
    order = plan(len(GROUPS)*SHAPE[0])
    selection = order[:N]
    samples = []
    seen, seen_external, excluded, ids = set(), set(), [], []
    with ThreadPoolExecutor(workers) as pool:
        files = dict(zip(GROUPS,pool.map(_header,GROUPS)))
        print("B field headers verified",len(files),flush=True)
        reserve = {g:iter([item for item in order[N:] if item[0]==g]) for g in GROUPS}
        todo = list(pool.map(_sample,selection))
        for n,(pair,row) in enumerate(zip(selection,todo)):
            while True:
                x,y,pin,start = row
                label = f"Gray-test-{pair[0]}-{pair[1]:03d}"
                external = digest(x[:,panel.MASK].tobytes())
                if pin not in seen and external not in seen_external:
                    break
                print("duplicate",label,flush=True)
                excluded.append(label)
                pair = next(reserve[pair[0]],None)
                if pair is None:
                    raise ValueError("parameter group exhausted before deduplication")
                row = _sample(pair)
            selection[n] = pair
            seen.add(pin)
            seen_external.add(external)
            ids.append(label)
            samples.append((x,y,pin,start))
    x,y,pins,starts = zip(*samples)
    if len(set(ids)) != N or len(set(pins)) != N:
        raise ValueError("repeated trajectory or raw bytes")
    x = np.stack(x)
    raw_hash = _npz(raw/"Gray.test.npz",x=x,y=np.stack(y),group=np.asarray(ids))
    public_hash = _npz(public/"Gray.test.npz",readings=x[:,:,panel.MASK])
    part = dict(count=N,sha256=raw_hash,ranges=dict(zip(ids,pins)),
                offsets=dict(zip(ids,starts)),range_length=FRAME*7,
                groups={label:g for label,(g,_) in zip(ids,selection)})
    record = dict(task="Gray",split="official test",repo=REPO,revision=REV,files=files,
                  observed_field=FIELD,target_field=FIELD,observed_frames=list(range(FIRST,FIRST+5)),
                  target_frames=[FIRST+5,FIRST+6],zero_based=True,public_sha256=public_hash,
                  selection="candidate-gray-v1 stratified round robin using SHA-256, replace duplicate raw or public traces within parameter group",
                  duplicate_exclusions=excluded,
                  pooling="disjoint grid cell means, exterior native core zeroed before pooling",
                  sites=np.argwhere(panel.MASK).tolist(),splits=dict(test=part))
    payload = (json.dumps(record,sort_keys=True,indent=2)+"\n").encode()
    _save(raw/"Gray.source.json",payload)
    print("Gray raw",raw_hash,"public",public_hash,"source",digest(payload))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("public",type=Path)
    p.add_argument("--workers",type=int,default=8)
    compile_panel(**vars(p.parse_args()))
