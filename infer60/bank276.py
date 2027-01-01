"""H276. All eight slots process the new DyMixOp observation packets.

Rebuild the same bank as H266 on each slot. There are no hidden
responses in these files. Everything including raw alternatives is
retained. The 94 numerically superseded columns are not used.
"""
import torch,sys,time,numpy as np
from pathlib import Path
from . import bases276 as d,compare266 as prior,predict242 as old,bank267 as symbol
from . import features261 as f,bank247 as common,bank248 as lag,bank252 as fix
from . import bank258 as proxy,bank260 as wave
from .registry import ar,save,table,SLOTS
from .report69 import archive
STAGE="bank276a"
BANK=(fix,common,lag,proxy,wave,symbol)
BASE=tuple((t,names)for t,names in zip(old.BRANCHES,old.LABELS)if t not in fix.BRANCHES)
ALL=tuple((t,lab)for mod in BANK for t,lab in zip(mod.BRANCHES,mod.NAMES)if mod!=common or t not in old.BRANCHES)
RAW=(*zip(old.BRANCHES,old.LABELS),*((k,l)for k,l in ALL if k not in old.BRANCHES))
NAMES=tuple(key+"_"+s for key,lab in RAW for s in lab)
assert len(set(NAMES))==len(NAMES)==387


def file(root,k,i,part):return root/f"{k}_{i}_{part}.npz"


def fetch(home,root,k,i,h,q,key,labels,call):
    path=file(root,k,i,key)
    tag=path.with_suffix(".json")
    if tag.exists():
        meta=ar.get(tag)
        assert (meta["key"],meta["slot"],meta["panel"],meta["input"])==(key,i,k,d.KEY)
        v=ar.load(path,meta["sha"])
        return {name:torch.as_tensor(x,device="cuda")for name,x in v.items()}
    tick=prior.timed
    t=tick()
    out=call()
    elapsed=tick()-t
    assert len(out)==3
    a,b,c=out
    assert a.shape==(len(q),2,len(labels),16)
    assert a.isfinite().all()and b.isfinite().all()and c.shape==(len(q),)
    v=dict(pred=a,info=b,valid=c)
    sha=save(path,**{name:x.cpu().numpy()for name,x in v.items()})
    ar.put(tag,dict(sha=sha,key=key,slot=i,panel=k,labels=labels,seconds=elapsed,input=d.KEY,rows=len(q),
         invalid=int((~c).sum())))
    print("done",k,i,key,round(elapsed,3),int((~c).sum()),flush=True)
    return v


def panel(root,home,k,i):
    h,q=d.get(home,k,14)
    h,q=h[i::8].contiguous(),q[i::8].contiguous()
    x={}
    for mod in BANK:
        for key,fun,lab in zip(mod.BRANCHES,mod.METHODS,mod.NAMES):
            if key in x:continue
            x[key]=fetch(home,root,k,i,h,q,key,lab,lambda:mod.compute(h,q,key,fun)[0])
    for key,lab,fun in zip(old.BRANCHES,old.LABELS,old.MODS):
        if key in x:continue
        x[key]=fetch(home,root,k,i,h,q,key,lab,lambda:old.runone(fun,key,h,q,[],0))
    assert set(x)=={key for key,_ in RAW}
    fn=file(root,k,i,"features")
    tag=fn.with_suffix(".json")
    if tag.exists():
        assert ar.stamp(fn)==ar.get(tag)["sha"]
        return
    t=prior.timed()
    obs=f.extract(h,q,x)
    cost=prior.timed()-t
    values={key:(v if key in ("m","scale")else v.float()).cpu().numpy()for key,v in obs.items()}
    sha=save(fn,**values)
    ar.put(tag,dict(sha=sha,key="features",slot=i,panel=k,labels=f.NAMES,input=d.KEY,seconds=cost,rows=len(q),invalid=0))


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    d.b.timecheck()
    for k in d.PARTS:panel(root,home,k,i)
    print("end",i,flush=True)


def seal(root,home):
    rows=[]
    files={}
    for k in d.PARTS:
        for i in SLOTS:
            for key,lab in (*RAW,("features",f.NAMES)):
                fn=file(root,k,i,key)
                tag=fn.with_suffix(".json")
                r=ar.get(tag)
                assert (r["key"],r["slot"],r["panel"],r["input"])==(key,i,k,d.KEY)
                assert tuple(r["labels"])==tuple(lab)and ar.stamp(fn)==r["sha"]
                files[fn.name]=dict(sha=r["sha"],metadata=ar.stamp(tag))
                rows.append({z:r[z]for z in ("panel","slot","key","seconds","rows","invalid")})
    table(root/"timing.csv",rows)
    ar.put(root/"sealed.json",dict(input=d.KEY,files=files,names=NAMES,timing=ar.stamp(root/"timing.csv")))
    print("locked",ar.stamp(root/"sealed.json"),len(files),sum(t["invalid"]for t in rows))
    archive(home,root,["timing.csv","sealed.json"],"pack276_")


def read(home,k,doc,kind="features"):
    parts=[]
    for i in SLOTS:
        fn=file(home/STAGE,k,i,kind)
        a,r=prior.check(fn,doc["files"][fn.name])
        assert (r["panel"],r["slot"],r["key"],r["input"])==(k,i,kind,d.KEY)
        parts.append({key:torch.as_tensor(v,device="cuda")for key,v in a.items()})
    return {key:prior.scatter([part[key]for part in parts],2 if kind=="features"else 1)for key in parts[0]}


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
