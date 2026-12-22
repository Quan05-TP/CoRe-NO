"""Train the locked readers. This module has no target archive dependency.

Each GPU runs one seed. Variant order rotates across workers. Checkpoint
files are written before receipts, and a resumed job checks their hashes.
All non-persistent buffers are included in the snapshot for replay.
"""
from pathlib import Path
import sys,os,time,json,hashlib,io,gc
import torch
import numpy as np
from . import fit,panels,protocol as P,reader,pack,modalcheck as mc,kernels,laws
from .ranges import sha,write,put

def device():
    d=torch.cuda.get_device_properties(torch.cuda.current_device())
    return dict(name=d.name,torch=str(torch.__version__),cuda=torch.version.cuda,
                sm=[d.major,d.minor],total=d.total_memory)

def sources(root,name,view,mode):
    return [p for pair in panels.sources(root,name,view)for p,fam in zip(pair,panels.FAMILIES)
            if mode in ("both",fam)]

def key(mode,name,seed,arm):
    return f"{mode}_{name}_{seed}_{arm}"

def draw(slot,stage):
    if stage=="main":
        return [("both",name,P.VIEW,P.CAP,P.NEURAL) for name in P.PLANS]
    if stage=="strict":
        return [(f,name,P.SOURCE_ONLY,P.TRANSFER_CAP,P.STRICT)
                for f in panels.FAMILIES for name in P.PLANS]
    raise ValueError(stage)

def tasks(slot,stage):
    rows=draw(slot,stage)
    rows=rows[slot%len(rows):]+rows[:slot%len(rows)]
    for i,(mode,name,view,cap,arms)in enumerate(rows):
        start=(slot*5+3*i)%len(arms)
        yield mode,name,view,cap,arms[start:]+arms[:start]

def listjobs(stage):
    return {key(mode,name,seed,arm):(slot,mode,name,view,cap,arm,seed)
            for slot,seed in enumerate(P.SEEDS)
            for mode,name,view,cap,arms in tasks(slot,stage)for arm in arms}

def tocpu(values):
    return {k:v.detach().cpu().clone()for k,v in values.items()}

def checkpoint(path,content):
    f=io.BytesIO()
    torch.save(content,f)
    tmp=path.with_suffix(".pending")
    tmp.write_bytes(f.getvalue())
    tmp.replace(path)
    return sha(f.getvalue())

def checked(path,pin):
    if pack.get_digest(path)!=pin:raise ValueError(str(path))
    return torch.load(path,map_location="cpu",weights_only=True)

def calibrate(model,data,seed):
    # Equal solver representation, no reused optimizer example.
    x,y=kernels.pooled(data["cal"],49152)
    _,a,f,s=mc.features(model,x)
    cal=mc.fit(f,a,y/s,seed+3781)
    rate=(mc.value(a,(y/s)@laws.dct().to(y.device))>0).float().mean(0).cpu().tolist()
    return cal,len(x),rate

def train(root,slot,stage):
    if (root/"labels").exists()or(root/"seal.json").exists():raise ValueError("closed")
    if not (0<=slot<len(P.SEEDS)):raise ValueError(slot)
    out=root/"weights"/stage
    out.mkdir(exist_ok=True,parents=True)
    seed=P.SEEDS[slot]
    hw=device()
    print("training",slot,stage,seed,hw["name"],flush=True)
    fit.seedall(seed)
    a=torch.eye(64,device="cuda")
    _=a@a
    torch.cuda.synchronize()
    for mode,name,view,cap,arms in tasks(slot,stage):
        data=panels.dataset(root,name,view,mode)
        counts={k:[len(a)for a,b in groups]for k,groups in data.items()}
        ordered=sources(root,name,view,mode)
        for arm in arms:
            stub=key(mode,name,seed,arm)
            receipt=out/(stub+".json")
            file=out/(stub+".pt")
            if receipt.exists():
                r=json.loads(receipt.read_bytes())
                if r["sha"]!=pack.get_digest(file)or r["source"]!=ordered or r["cap"]!=cap:
                    raise ValueError("incompatible restart "+stub)
                continue
            fit.seedall(seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t=time.monotonic()
            model=reader.make(name,arm,data).cuda()
            info,weights,fixed=fit.train(model,data["fit"],data["dev"],seed,arm,
                cap=cap,base=fit.elapsed(t),batch=P.BATCH,limit=600000,formal=True,
                fixed_steps=P.FIXED,warm_lr=P.RATE,anneal=True)
            if fixed is None or info["chosen"]<=0 or max(r[1]for r in info["checks"])>cap:
                raise ValueError("checkpoint funding "+stub)
            t=time.monotonic()
            cal,n,rate=calibrate(model,data,seed)
            time_cal=fit.elapsed(t)
            if time_cal>P.CAL_MAX:raise ValueError(("calibration cap",time_cal))
            state=dict(weights=tocpu(weights),fixed=tocpu(fixed),
                        buffers=tocpu(dict(model.named_buffers())),cal=tocpu(cal.state_dict()))
            digest=checkpoint(file,state)
            info.update(layout=name,mode=mode,view=view,stage=stage,slot=slot,hw=hw,source=ordered,
                        counts=counts,cal_n=n,cal_rate=rate,cal_seconds=time_cal,sha=digest,
                        peak=torch.cuda.max_memory_allocated())
            write(receipt,info)
            print(stub,info["steps"],info["chosen"],round(info["funding"],3),
                  round(time_cal,3),round(info["dev"],6),flush=True)
            del model,weights,fixed,cal,state
            gc.collect()
        del data
    print("TRAIN COMPLETE",stage,slot,flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for stage in sys.argv[3:]:train(Path(sys.argv[1]),int(sys.argv[2]),stage)
