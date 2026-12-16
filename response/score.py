"""Frozen, full-field, grouped response scoring. No fitting or model selection.

K16_shuffle rotates only the already revealed readings within each object by
one site, preserving the selected positions and each complete time history.
The shuffled view is a diagnostic, not an additional benchmark.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from atlas.episodes import Cases, reveal, uniform
from .batch import pack_frozen, source_stream


TILE = 1024


def _digest(file):
    h = hashlib.sha256()
    for data in iter(lambda: file.read(1 << 20), b""):
        h.update(data)
    return h.hexdigest()


def _proof(row, out):
    key = row["id"]
    if not key or key in (".", "..") or "/" in key or "\\" in key:
        raise ValueError("invalid score id")
    stamp = (out/"freeze.json").read_bytes()
    sha = json.loads(stamp)["weights"][key]
    done = json.loads((out/"done"/(key+".json")).read_text(encoding="utf8"))
    spec = hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if (done.get("key", done.get("id")) != key or done.get("id", key) != key
            or done.get("sha256") != sha or done.get("spec_sha256") != spec
            or done.get("smoke") or done.get("failed")):
        raise ValueError("fit receipt disagrees with frozen row "+key)
    path = out/"weights"/(key+".pt")
    if path.is_symlink():
        raise ValueError("expected a regular frozen checkpoint")
    with path.open("rb") as f:
        if _digest(f) != sha:
            raise ValueError("changed frozen weights "+key)
    return dict(sha256=sha, spec_sha256=spec, freeze_sha256=hashlib.sha256(stamp).hexdigest())


def _load(row, root, out, device, proof):
    from .fit import build_model
    streams = source_stream(root, row, device)
    try:
        model = build_model(row, streams, device)
        with (out/"weights"/(row["id"]+".pt")).open("rb") as f:
            if _digest(f) != proof["sha256"]:
                raise ValueError("checkpoint changed before load")
            f.seek(0)
            model.load_state_dict(torch.load(f, weights_only=True, map_location=device), strict=True)
        return model.eval(), streams.norm
    finally:
        for split in (streams.train, streams.val):
            for cases in split.values():
                cases.load.cache_clear()


def _reference(train):
    # Only the metric sees these target-domain train scales in transfer.
    # Combine block moments to avoid concatenating entire CY histories.
    mean, ss, count = 0., 0., 0
    for start in range(0,len(train),128):
        a = np.concatenate([train[i]["y"] for i in range(start,min(len(train),start+128))])
        a = a.astype(np.float64)
        n = len(a)
        center = a.mean(0)
        delta = center-mean
        ss = ss + ((a-center)**2).sum(0) + delta**2*(count*n/(count+n))
        mean = mean + delta*(n/(count+n))
        count += n
    return np.maximum(np.sqrt(ss/count),1.e-7)


def _batches(data):
    rows, longest = [], 0
    for i in range(len(data)):
        r = data[i]
        n = len(r["q"])
        if rows and (len(rows)>=8 or (len(rows)+1)*max(n,longest)>8192):
            yield rows
            rows, longest = [], 0
        rows.append(r)
        longest = max(n,longest)
    if rows:
        yield rows


def _views(b, sy):
    yield "K0", 0, reveal(b, sy, uniform(sy,0), acquisition=False)
    if not sy.size(1):
        return
    if sy.size(1) not in (16,32):
        raise ValueError("K16 requires an audited 16- or 32-site panel")
    mask = uniform(sy,16)
    visible = reveal(b,sy,mask,acquisition=False)
    yield "K16", 16, visible
    readings = visible["sy"].clone()
    stride = sy.size(1)//16
    readings[:,::stride] = readings[:,::stride].roll(1,1)
    yield "K16_shuffle", 16, dict(visible, sy=readings)


def _errors(model, b, y, scale):
    c = len(scale)
    total = torch.zeros(len(y), c, device=y.device, dtype=torch.float64)
    for start in range(0,y.shape[1],TILE):
        sl = slice(start,start+TILE)
        sub = dict(b, q=b["q"][:,sl], w=b["w"][:,sl])
        mu = model(sub)["mean"]
        if mu.shape != y[:,sl].shape:
            raise ValueError("wrong predicted field shape")
        delta = (mu[...,:c].double()-y[:,sl,:c].double())*b["ystd"][:,None,:c]
        # Keep weights normalized over the full field, never per tile.
        total += (delta.square()*sub["w"][...,None]).sum(1)
    channel = total.sqrt()
    scaled = channel/scale
    values = torch.cat((scaled.square().mean(1,keepdim=True).sqrt(), channel, scaled),dim=1)
    arr = values.cpu().numpy()
    if not np.isfinite(arr).all():
        raise FloatingPointError("non-finite frozen field error")
    return arr


def _metrics(v):
    c = (len(v)-1)//2
    return dict(rmse=float(v[0]),physical_rmse=v[1:1+c].tolist(),
                channel_rmse=v[1+c:].tolist())


def _panel(task, support, view, k, layer, groups):
    # One equal vote per independent group. Collapses all windows in a
    # trajectory and both counterfactual worlds before averaging groups.
    details, values = [], []
    for group,(s,n,points) in sorted(groups.items()):
        values.append(s/n)
        details.append(dict(group=group,n=n,points=points,**_metrics(s/n)))
    return dict(task=task,support=support,view=view,k=k,layer=layer,
                n_groups=len(groups),n_objects=sum(g["n"] for g in details),
                groups=details,**_metrics(np.mean(values,axis=0)))


def _task(model, row, task, root, device, norms):
    transfer = row["track"] in ("transfer","heldout")
    data = Cases(root, task, "test")
    train = Cases(root, task, "train")
    train.load = lru_cache(maxsize=256)(train._load)
    try:
        reference = _reference(train) if transfer else norms[task][1]
        scale = torch.as_tensor(reference, dtype=torch.float64, device=device)
        train.load.cache_clear()
        totals = defaultdict(dict)
        for rows in _batches(data):
            for count in ((0,16,64) if transfer else (0,)):
                b,y,sy = pack_frozen(rows, task, train, device, dict(row,support_count=count),
                                     stats=None if transfer else norms[task])
                for view,k,batch in _views(b,sy):
                    errors = _errors(model,batch,y,scale)
                    for r,err in zip(rows,errors):
                        layer = str(r.get("layer","main"))
                        groups = totals[count,view,k,layer]
                        g = str(r["group"])
                        s,n,points = groups.get(g,(0.,0,0))
                        groups[g] = (s+err,n+1,points+len(r["q"]))
        if not totals:
            raise ValueError("no test objects "+task)
        return [_panel(task,*key,groups) for key,groups in sorted(totals.items())]
    finally:
        data.load.cache_clear()
        train.load.cache_clear()


@torch.inference_mode()
def score(row, root, out, device):
    """Score one manifest row after checking the freeze, fit receipt and weights."""
    root, out, device = Path(root), Path(out), torch.device(device)
    proof = _proof(row,out)
    key = row["id"]
    tasks = tuple(row["targets"])
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("expected distinct scoring targets")
    if row["track"] in ("transfer","heldout") and set(tasks).intersection(row["domains"]):
        raise ValueError("transfer target was a training domain")
    dst = out/"scored"/(key+".json")
    if dst.exists():
        old = json.loads(dst.read_text(encoding="utf8"))
        if old.get("id") != key or not old.get("panels") or any(old.get(k)!=v for k,v in proof.items()):
            raise ValueError("existing score disagrees with frozen row")
        return old
    model, norms = _load(row,root,out,device,proof)
    panels = []
    for task in tasks:
        panels.extend(_task(model,row,task,root,device,norms))
    result = dict(id=key,key=key,model=row["model"],track=row["track"],task=row["task"],
                  seed=int(row["seed"]),panels=panels,**proof)
    if _proof(row,out) != proof:
        raise ValueError("freeze changed during scoring")
    dst.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp = tempfile.mkstemp(dir=dst.parent,prefix="."+key+".",suffix=".tmp")
    try:
        with os.fdopen(fd,"w",encoding="utf8") as f:
            json.dump(result,f,allow_nan=False,separators=(",",":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,dst)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return result
