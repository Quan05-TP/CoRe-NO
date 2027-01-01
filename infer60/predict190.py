"""H190. Untuned H185 transfer on unfamiliar initial spectra."""
from pathlib import Path
import sys,time,torch,numpy as np
from . import predict185 as h,bases189 as d
from .registry import ar,table,save,SLOTS
from .report69 import archive

STAGE="pred190a"


def file(root,p,i):return root/f"{p}_s{i}.npz"


@torch.no_grad()
def safe(x,y,failures,start):
    try:
        a,t=h.n.solve(x,y)
        b,u=h.w.solve(x,y)
        z,g=h.combine(a,t,b,u)
        assert z.isfinite().all() and g.isfinite().all() and t.isfinite().all()and u.isfinite().all()
        flag=torch.ones(len(x),device=x.device,dtype=torch.bool)
        return z,t,u,g,flag
    except (AssertionError,torch.linalg.LinAlgError)as exc:
        err=type(exc).__name__
    if len(x)>1:
        k=len(x)//2
        left=safe(x[:k],y[:k],failures,start)
        right=safe(x[k:],y[k:],failures,start+k)
        return tuple(torch.cat(t)for t in zip(left,right))
    failures.append((start,err))
    zero=lambda *shape:torch.zeros(*shape,dtype=torch.double,device=x.device)
    return (zero(1,2,len(h.NAMES),16),zero(1,2,len(h.n.INFO)),zero(1,2,len(h.n.INFO)),zero(1,2),zero(1).bool())


def run(root,home,i):
    d.b.timecheck()
    tick=lambda:d.b.clock("cuda")
    for pos in (0,4,8,1,5,9,3,7,11,2,6,10):
        p=d.PARTS[pos]
        path=file(root,p,i)
        if path.with_suffix(".json").exists():
            assert ar.stamp(path)==ar.get(path.with_suffix(".json"))["sha"]
            continue
        x,y=d.get(home,p,14)
        x,y=x[i::8].contiguous(),y[i::8].contiguous()
        start=tick()
        errors=[]
        z,t,u,g,flag=safe(x,y,errors,0)
        sec=tick()-start
        assert z.shape==(25,2,len(h.NAMES),16) and len(errors)==int((~flag).sum())
        sha=save(path,pred=z.cpu().numpy(),narrow=t.cpu().numpy(),wide=u.cpu().numpy(),
                 weight=g.cpu().numpy(),valid=flag.cpu().numpy())
        ar.put(path.with_suffix(".json"),dict(panel=p,slot=i,key=d.KEY,names=h.NAMES,
               sha=sha,errors=errors,seconds=sec))
        print("fit",p,i,len(errors),round(sec,2),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    entries={}
    costs=[]
    for p in d.PARTS:
        for i in SLOTS:
            path=file(root,p,i)
            tag=path.with_suffix(".json")
            item=ar.get(tag)
            assert ar.stamp(path)==item["sha"] and tuple(item["names"])==h.NAMES
            assert (item["key"],item["slot"],item["panel"])==(d.KEY,i,p)
            entries[path.name]=dict(sha=item["sha"],metadata=ar.stamp(tag))
            costs.append(dict(panel=p,slot=i,failures=len(item["errors"]),seconds=item["seconds"]))
    assert len(entries)==96
    table(root/"times.csv",costs)
    ar.put(root/"sealed.json",dict(history=d.KEY,files=entries,names=h.NAMES,
           method=h.PRIMARY,times=ar.stamp(root/"times.csv")))
    print("locked",ar.stamp(root/"sealed.json"),"failed",sum(v["failures"]for v in costs),flush=True)
    archive(home,root,["times.csv","sealed.json"],"pack190_")


if __name__=="__main__":
    name,path,slot=sys.argv[1:]
    assert name==STAGE
    if slot=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(slot))
