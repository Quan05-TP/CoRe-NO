"""H201. One frozen branch on all unseen inputs. No answer access."""
from pathlib import Path
import torch,sys,time,numpy as np
from . import engine200 as engine,bases189 as shifted,bases191 as native,predict190 as prev
from .registry import ar,save,table,SLOTS
from .report69 import archive

SIM="sim198a"
SIMKEY="f8b571857e9d4ab4e3a95f8c590920b9aeaf5f3d9be0d50e794250203788afd8"
SIMULATED=("Drift","Flux","Source","Mixture","Saturation","Sine","Switch","Hidden")
SYN=tuple("4_"+v for v in SIMULATED)
PARTS=shifted.PARTS+native.PARTS+SYN
ROOT="pred201a"
PRIOR="pred201b"
KEYS=(shifted.KEY,native.KEY,SIMKEY)
OLD=prev.h
G=14
b=shifted.b


def ordered():
    pending=[list(SYN),list(native.PARTS),list(shifted.PARTS)]
    while any(pending):
        for group in pending:
            if group:yield group.pop(0)


def observed(home,p,device="cuda"):
    if p in SYN:
        import csv
        folder=home/SIM
        assert ar.stamp(folder/"checks.csv")==SIMKEY
        with (folder/"checks.csv").open()as f:item=list(csv.DictReader(f))[SYN.index(p)]
        assert "4_"+item["panel"]==p and int(item["count"])==256
        a=ar.load(folder/(p[2:]+"_input.npz"),item["input"])
        assert set(a)=={"h","q"}
        h,q=[torch.as_tensor(a[name],device=device)for name in ("h","q")]
        grid=128
        key=SIMKEY
    else:
        d=native if p in native.PARTS else shifted
        h,q=d.get(home,p,G,device)
        grid=ar.get(home/d.INPUT/"inventory.json")[p]["grid"]
        key=d.KEY
    assert (len(h),h.size(1),q.size(1),q.size(2))==(200 if p in shifted.PARTS else 256,4060,2,75)
    return h,q,grid,key


def path(root,p,i):return root/f"{p}_s{i}.npz"


def safe(fn,h,q,n,errors,offset=0):
    try:
        v,t=fn(h,q,n)
        assert v.isfinite().all()and t.isfinite().all()
        return v,t,torch.ones(len(h),device=h.device,dtype=torch.bool)
    except (AssertionError,torch.linalg.LinAlgError)as exc:
        code=type(exc).__name__
    if len(h)>1:
        k=len(h)//2
        a=safe(fn,h[:k],q[:k],n,errors,offset)
        b=safe(fn,h[k:],q[k:],n,errors,offset+k)
        return tuple(torch.cat(t)for t in zip(a,b))
    errors.append((offset,code))
    return h.new_zeros(1,2,len(engine.VIEW),16,dtype=torch.double),h.new_zeros(1,2,len(engine.INFO),dtype=torch.double),h.new_zeros(1,dtype=torch.bool)


def tasks(root):
    return tuple(ordered())if root.name==ROOT else SYN


@torch.no_grad()
def run(root,home,i):
    b.timecheck()
    tick=lambda:b.clock("cuda")
    names=engine.VIEW if root.name==ROOT else OLD.NAMES
    for p in tasks(root):
        f=path(root,p,i)
        if f.with_suffix(".json").exists():
            assert ar.stamp(f)==ar.get(f.with_suffix(".json"))["sha"]
            continue
        h,q,n,key=observed(home,p)
        h,q=h[i::8].contiguous(),q[i::8].contiguous()
        errors=[]
        start=tick()
        if root.name==ROOT:
            z,t,flag=safe(engine.solve,h,q,n,errors)
            extra=dict(info=t)
        else:
            assert n==128 and root.name==PRIOR
            z,t,u,g,flag=prev.safe(h,q,errors,0)
            extra=dict(narrow=t,wide=u,weight=g)
        sec=tick()-start
        assert z.shape==(len(h),2,len(names),16)and len(errors)==int((~flag).sum())
        sha=save(f,**{k:v.cpu().numpy()for k,v in dict(pred=z,valid=flag,**extra).items()})
        ar.put(f.with_suffix(".json"),dict(panel=p,slot=i,key=key,grid=n,count=len(h),
               names=names,sha=sha,errors=errors,seconds=sec))
        print("completed",p,i,len(errors),round(sec,2),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    entries={}
    costs=[]
    names=engine.VIEW if root.name==ROOT else OLD.NAMES
    for p in tasks(root):
        for i in SLOTS:
            f=path(root,p,i)
            tag=f.with_suffix(".json")
            item=ar.get(tag)
            assert ar.stamp(f)==item["sha"] and tuple(item["names"])==names
            assert (item["key"],item["slot"],item["panel"])==(KEYS[0 if p in shifted.PARTS else 1 if p in native.PARTS else 2],i,p)
            assert item["count"]==(25 if p in shifted.PARTS else 32)
            entries[f.name]=dict(sha=item["sha"],metadata=ar.stamp(tag))
            costs.append(dict(panel=p,slot=i,failures=len(item["errors"]),count=item["count"],seconds=item["seconds"]))
    assert len(entries)==8*len(tasks(root))
    table(root/"times.csv",costs)
    ar.put(root/"sealed.json",dict(history=KEYS,files=entries,names=names,times=ar.stamp(root/"times.csv")))
    print("locked",ar.stamp(root/"sealed.json"),"failed",sum(v["failures"]for v in costs),flush=True)
    archive(home,root,["times.csv","sealed.json"],"pack"+root.name[4:]+"_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder in (ROOT,PRIOR)
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
