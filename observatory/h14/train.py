"""One GPU per seed. Same device-time cap, and paired checkpoints through step 512."""
from pathlib import Path
import json
import math
import statistics
import sys
import time
import torch
import numpy as np
from .model import criterion as objective
from observatory.inputs import sha
from .prepare import TASKS as FOLDS
from observatory.train import setup
from . import model, laws, prepare, policy, propagation

CAP=12.
STEPS=(16,32,64,128,256,384,512)
BATCH=32
BLOCK=16


def pins(root,t):
    paths=[Path(m.__file__) for m in (model,laws,prepare,policy,policy.menu,propagation)]
    paths.extend([Path(__file__),root/"manifests"/(t+".json"),root/"cache"/(t+".npz")])
    return {p.name:sha(p) for p in paths}


def jobs(slot):
    for i,t in enumerate(FOLDS):
        for j in range(len(model.ARMS)):
            yield t,model.ARMS[(j+slot+2*i)%len(model.ARMS)]


def data(c):
    n=int(c["cut"])
    ids=np.repeat(np.arange(prepare.PLANS),n)
    rows=np.tile(np.arange(n),prepare.PLANS)
    val=np.tile(np.arange(n,n+prepare.N["val"]),prepare.PLANS)
    val_ids=np.repeat(np.arange(prepare.PLANS),prepare.N["val"])
    def group(k,r):
        return tuple(torch.as_tensor(v,device="cuda") for v in
                     (c["z"][k,r],k.astype("i8"),c["feat"][k,r],c["y"][k,r]))
    return group(ids,rows),group(val_ids,val)


def state(m):
    return {k:v.detach().clone() for k,v in m.state_dict().items()}


def fit(c,arm,seed,cap=CAP):
    wall=time.monotonic()
    torch.manual_seed(seed)
    rng=torch.Generator(device="cuda").manual_seed(104+seed)
    train,val=data(c)
    m=model.Reader(arm).cuda()
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.002,weight_decay=.0005,fused=True)
    ids=torch.arange(BATCH,device="cuda")
    event=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    def step():
        inputs=[a.index_select(0,ids) for a in train]
        loss=m.loss(*inputs)
        loss.backward()
        return loss
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        step()
    opt.zero_grad(set_to_none=True)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        loss=step()
    event[0].record()
    g.replay()
    event[1].record()
    event[1].synchronize()
    initial=float(objective(torch.zeros_like(val[3]),val[3]))
    elapsed=discarded=0.
    checks=[]
    best=math.inf
    best_step=0
    count=0
    later=1
    times=[]
    saved={}
    @torch.no_grad()
    def check():
        nonlocal best,best_step
        m.eval()
        score=float(objective(m(*val[:3]),val[3]))
        if not math.isfinite(score):
            raise FloatingPointError(arm)
        checks.append((count,elapsed,score))
        if score<best:
            best,best_step=score,count
            saved["clock"]=state(m)
        if count==512:
            saved["steps"]=saved["clock"]
        m.train()

    while not times or elapsed+statistics.median(times[-5:])<cap:
        before=state(m)
        event[0].record()
        draw=torch.randint(len(train[0]),(BLOCK,BATCH),device="cuda",generator=rng)
        for idx in draw.unbind(0):
            ids.copy_(idx)
            g.replay()
            opt.step()
        event[1].record()
        event[1].synchronize()
        dt=event[0].elapsed_time(event[1])*.001
        if not dt>0 or not math.isfinite(float(loss)):
            raise FloatingPointError(arm)
        if elapsed+dt>cap:
            discarded=dt
            m.load_state_dict(before)
            break
        elapsed+=dt
        times.append(dt)
        count+=BLOCK
        if count in STEPS:
            check()
        elif count>512 and later<=2 and elapsed>=cap*later/3.:
            check()
            later+=1
    if checks and count!=checks[-1][0]:
        check()
    if len(checks)!=10 or "steps" not in saved:
        raise ValueError(("insufficient distinct checks",arm,count,len(checks)))
    fixed=min(checks[:len(STEPS)],key=lambda row:row[-1])
    meta=dict(seed=seed,arm=arm,cap=cap,seconds=elapsed,steps=count,discarded=discarded,
              params=sum(p.numel() for p in m.parameters() if p.requires_grad),
              prior=initial,clock_step=best_step,
              steps_step=fixed[0],checks=checks,
              wall=time.monotonic()-wall,device=torch.cuda.get_device_name(),
              torch=str(torch.__version__))
    return saved,meta


def paths(root,t,arm,seed):
    base=root/"fits"/f"{t}.{arm}.{seed}"
    return Path(str(base)+".pt"),Path(str(base)+".json")


def receipt(root,t,arm,seed):
    pt,r=paths(root,t,arm,seed)
    a=json.loads(r.read_bytes())
    if (a["pins"]!=pins(root,t) or a["seed"]!=seed or a["arm"]!=arm or a["fold"]!=t
            or a["sha"]!=sha(pt) or a["cap"]!=CAP or not 0<a["seconds"]<=CAP
            or len(a["checks"])!=10 or "A800" not in a["device"]):
        raise ValueError(str(r))
    return a


def run(root,slot,task=None):
    setup(slot)
    if (root/"labels").exists():
        raise ValueError("unexpected response data")
    (root/"fits").mkdir(exist_ok=True)
    for t,arm in jobs(slot):
        if task is not None and t!=task:
            continue
        pt,r=paths(root,t,arm,slot)
        if r.exists():
            receipt(root,t,arm,slot)
            continue
        print("start",t,arm,slot,flush=True)
        hashes=pins(root,t)
        c=prepare.read(root/"cache"/(t+".npz"))
        with torch.cuda.stream(torch.cuda.Stream()):
            saved,meta=fit(c,arm,slot)
            torch.cuda.synchronize()
        tmp=pt.with_suffix(".partial")
        torch.save(saved,tmp)
        tmp.replace(pt)
        meta.update(fold=t,pins=hashes,sha=sha(pt))
        tmp.write_text(json.dumps(meta,allow_nan=False))
        tmp.replace(r)
        print("done",t,arm,slot,meta["steps"],meta["clock_step"],round(meta["wall"],2),flush=True)
        del saved
    print("TRAIN COMPLETE",slot,task or "all",flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
