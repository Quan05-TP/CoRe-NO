"""One local device per worker, with disjoint seed sharding and verified resume.

Example for the first of eight workers on a shared filesystem

    CUDA_VISIBLE_DEVICES=0 python -Bu -m chronos.runner PUBLIC ROOT --slot 0 --slots 8

The worker only consumes files exported by chronos.panel. Input selection
and data hashing exclude target-family training and validation archives
except for the explicitly within-family vertical velocity task.
"""
import os
for _var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import warnings

import numpy as np
import torch

from ident import neural as base
from . import neural, optimize, panel


TASKS = panel.FAMILIES+("RBv",)


def _require(valid, why):
    if not valid:
        raise ValueError(why)


def _sha(path):
    _require(path.is_file() and not path.is_symlink(), "missing or linked "+path.name)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def _bind(root, key, spec):
    """Create an immutable contract shared by concurrent workers."""
    path = root/key
    if not path.exists():
        with TemporaryDirectory(dir=root) as tmp:
            staging = Path(tmp)/"contract"
            staging.write_bytes(_json(spec))
            try:
                os.link(staging,path)
            except FileExistsError:
                pass
    _require(not path.is_symlink() and path.read_bytes()==_json(spec),
             "incompatible run contract "+key)


def _pins(public, task):
    sources = [task] if task=="RBv" else [t for t in panel.FAMILIES if t!=task]
    names = [t+"."+s+".npz" for s in ("train","val") for t in sources]+[task+".test.npz"]
    pins = {name:_sha(public/name) for name in names}
    manifest = public/"manifest.json"
    if manifest.is_file():
        _require(not manifest.is_symlink(), "linked manifest")
        listed = json.loads(manifest.read_bytes())
        _require(all(listed[k][1]==v for k,v in pins.items()),"changed exported archive")
    return pins


def _data(public, task, layout, device, pins):
    x,y = panel.fetch(public,task,layout,"train")
    vx,vy = panel.fetch(public,task,layout,"val")
    tx,loc,scale = panel.fetch(public,task,layout,"test")
    arrays = (x,y,vx,vy,tx)
    _require(all(np.isfinite(a).all() for a in (*arrays,loc,scale)) and
             loc.shape==scale.shape==(len(tx),1) and len(tx)>0 and np.all(scale>0),
             "invalid inputs")
    _require(_pins(public,task)==pins,"inputs changed during loading")
    tensors = [torch.as_tensor(t,dtype=torch.float32,device=device) for t in arrays]
    return (*tensors,loc,scale)


def _sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def _fit(spec, data, device, card):
    x,y,vx,vy,tx,loc,scale = data
    mask = panel.mask(spec["layout"])
    _sync(device)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always",RuntimeWarning)
        model,history = optimize.fit(spec["arm"],x,y,vx,vy,mask,spec["seed"],
                                     steps=spec["steps"],batch=spec["batch"],
                                     skip=spec["skip"],graph=spec["graph"])
    _sync(device)
    elapsed = time.perf_counter()-t0
    _require(not model.training and len(history)==8 and np.isfinite(history).all(),"invalid checkpoint")
    start = time.perf_counter()
    with torch.no_grad():
        raw = model(tx).detach().cpu().numpy()
    pred = (raw*scale+loc).astype("f4")
    inference = time.perf_counter()-start
    _require(pred.shape==(len(tx),100) and np.isfinite(pred).all(),"invalid predictions")
    b = BytesIO()
    np.savez(b,pred=pred)
    bits = b.getvalue()
    failures = [str(w.message) for w in records if "CUDA graph capture failed" in str(w.message)]
    row = dict(spec,seconds=elapsed,inference=inference,device_info=card,
               validation=history,best_step=sorted(optimize._schedule(spec["steps"]))[int(np.argmin(history))],
               params=sum(p.numel() for p in model.parameters()),train=len(x),val=len(vx),
               test=len(tx),graph_used=spec["graph"] and not failures,
               graph_fallback=bool(failures),prediction_sha256=hashlib.sha256(bits).hexdigest())
    return bits,row


def _publish(root, key, spec, data, device, card):
    """Publish a complete pair by directory rename, then link public views.

    A failure between links is recoverable. A foreign or altered file
    in either view is an error even if the committed copy is intact.
    """
    dest = root/"neural_commits"/key
    pred, timing = root/"pred"/(key+".npz"),root/"timing"/(key+".json")
    fresh = not dest.exists()
    if fresh:
        _require(not any(p.exists() or p.is_symlink() for p in (pred,timing,dest)),
                 "uncommitted output "+key)
        print("start",root.name,key,flush=True)
        bits,row = _fit(spec,data,device,card)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)/"result"
            stage.mkdir()
            (stage/pred.name).write_bytes(bits)
            (stage/timing.name).write_bytes(_json(row))
            (stage/"receipt").write_text(_sha(stage/timing.name),encoding="ascii")
            stage.rename(dest)
    _require(dest.is_dir() and not dest.is_symlink(),"invalid commit "+key)
    meta = dest/timing.name
    _require(_sha(meta)==(dest/"receipt").read_text(encoding="ascii"),"corrupt metadata "+key)
    row = json.loads(meta.read_bytes())
    _require(all(row[k]==v for k,v in spec.items()) and row["test"]==len(data[4]) and
             len(row["validation"])==8 and row["prediction_sha256"]==_sha(dest/pred.name),
             "changed fit "+key)
    for path in (timing,pred):
        if not path.exists():
            try:
                os.link(dest/path.name,path)
            except FileExistsError:
                pass
        _require(_sha(path)==_sha(dest/path.name),"conflicting result "+key)
    print("done" if fresh else "reuse",root.name,key,round(row["seconds"],3),
          "graph" if row["graph_used"] else "eager",flush=True)


def work(a):
    _require(0<=a.slot<a.slots and a.batch>0 and a.steps>=8,"invalid slot, batch or steps")
    for axis in (a.tasks,a.layouts,a.seeds,a.arms):
        _require(len(set(axis))==len(axis) and axis,"empty or duplicate selection")
    _require(min(a.seeds)>=0 and a.public.resolve()!=a.root.resolve(),"invalid seed or destination")
    torch.set_num_threads(1)
    device = torch.device(a.device)
    card = dict(torch=str(torch.__version__),numpy=np.__version__,device=a.device)
    if device.type=="cuda":
        _require(torch.cuda.device_count()==1,"expose exactly one CUDA device")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        card.update(name=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                    capability=list(torch.cuda.get_device_capability()),
                    memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    code = {k:_sha(Path(m.__file__)) for k,m in
            (("panel",panel),("neural",neural),("ident.neural",base),("optimize",optimize))}
    code["runner"] = _sha(Path(__file__))
    common = dict(steps=a.steps,batch=a.batch,graph=device.type=="cuda" and not a.no_graph,
                  device=a.device,code=code,tf32=False,version=1)
    a.root.mkdir(parents=True,exist_ok=True)
    _require(not a.root.is_symlink(),"linked output directory")
    _bind(a.root,"neural.json",common)
    inputs = {t:_pins(a.public,t) for t in a.tasks}
    for t,pins in inputs.items():
        _bind(a.root,"neural."+t+".inputs.json",pins)
    for layout in a.layouts:
        root = a.root/layout
        for sub in ("pred","timing","neural_commits"):
            p = root/sub
            _require(not root.is_symlink() and not p.is_symlink(),"linked output")
            p.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        if seed%a.slots!=a.slot:
            continue
        for layout in a.layouts:
            for task in a.tasks:
                data = _data(a.public,task,layout,device,inputs[task])
                for arm in a.arms:
                    spec = dict(common,arm=arm,task=task,layout=layout,seed=seed,skip=task!="RBv",
                                inputs=inputs[task],readings=panel.indices(layout).size*data[0].shape[1])
                    _publish(a.root/layout,f"{task}.{arm}.{seed}",spec,data,device,card)
    print("complete",a.slot,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("public",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--slot",type=int,default=0)
    p.add_argument("--slots",type=int,default=1)
    p.add_argument("--steps",type=int,default=512)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    p.add_argument("--layouts",nargs="+",choices=panel.LAYOUTS,default=panel.LAYOUTS)
    p.add_argument("--seeds",nargs="+",type=int,default=list(range(8)))
    p.add_argument("--arms",nargs="+",choices=neural.ARMS,default=neural.ARMS)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--no-graph",action="store_true")
    work(p.parse_args(argv))


if __name__=="__main__":
    main()
