"""Higher-resolution counterpart of the location-deletion branch for the blinded experiments."""
from pathlib import Path
import sys,torch
from . import predict201 as p,engine206 as engine
from .registry import ar,save,table,SLOTS
from .report69 import archive
ROOT="pred210a"
NAMES=engine.VIEW
ARGS=(7,.132,1,6)


def safe(h,q,n,errors,offset=0):
    try:
        v,t=engine.solve(h,q,n,*ARGS)
        assert v.isfinite().all() and t.isfinite().all()
        return v,t,torch.ones(len(h),device=h.device,dtype=torch.bool)
    except (AssertionError,torch.linalg.LinAlgError)as exc:code=type(exc).__name__
    if len(h)>1:
        k=len(h)//2
        a=safe(h[:k],q[:k],n,errors,offset)
        b=safe(h[k:],q[k:],n,errors,offset+k)
        return tuple(torch.cat(t)for t in zip(a,b))
    errors.append((offset,code))
    return (h.new_zeros(1,2,len(NAMES),16,dtype=torch.double),
            h.new_zeros(1,2,len(engine.INFO),dtype=torch.double),
            h.new_zeros(1,dtype=torch.bool))


@torch.no_grad()
def run(root,home,i):
    p.b.timecheck()
    tick=lambda:p.b.clock("cuda")
    for name in p.ordered():
        f=p.path(root,name,i)
        if f.with_suffix(".json").exists():
            assert ar.stamp(f)==ar.get(f.with_suffix(".json"))["sha"]
            continue
        h,q,n,key=p.observed(home,name)
        h,q=h[i::8].contiguous(),q[i::8].contiguous()
        errors=[]
        start=tick()
        z,t,flag=safe(h,q,n,errors)
        sec=tick()-start
        assert z.shape==(len(h),2,len(NAMES),16)and len(errors)==int((~flag).sum())
        sha=save(f,pred=z.cpu().numpy(),info=t.cpu().numpy(),valid=flag.cpu().numpy())
        ar.put(f.with_suffix(".json"),dict(panel=name,slot=i,key=key,grid=n,count=len(h),
               names=NAMES,sha=sha,errors=errors,seconds=sec))
        print("completed",name,i,len(errors),round(sec,2),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    entries={}
    costs=[]
    for name in p.ordered():
        for i in SLOTS:
            f=p.path(root,name,i)
            tag=f.with_suffix(".json")
            item=ar.get(tag)
            assert ar.stamp(f)==item["sha"] and tuple(item["names"])==NAMES
            assert (item["key"],item["slot"],item["panel"])==(p.KEYS[0 if name in p.shifted.PARTS else 1 if name in p.native.PARTS else 2],i,name)
            assert item["count"]==(25 if name in p.shifted.PARTS else 32)
            entries[f.name]=dict(sha=item["sha"],metadata=ar.stamp(tag))
            costs.append(dict(panel=name,slot=i,failures=len(item["errors"]),count=item["count"],seconds=item["seconds"]))
    assert len(entries)==8*len(p.PARTS)
    table(root/"times.csv",costs)
    ar.put(root/"sealed.json",dict(history=p.KEYS,files=entries,names=NAMES,times=ar.stamp(root/"times.csv")))
    print("locked",ar.stamp(root/"sealed.json"),"failed",sum(v["failures"]for v in costs),flush=True)
    archive(home,root,["times.csv","sealed.json"],"pack210_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==ROOT
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
