"""H252. Verify fixed batch shapes in observation-only inverse computation, with separate folds.

Each scenario has 24 train shards, two development, three calibration and
three pseudo-unseen shards. Genuine reserve labels are unavailable here.
"""
from . import simulate246 as data,bases241 as d,predict242 as f
from . import cross243 as x,evolve244 as u
from . import report150 as rep
from .registry import ar,save,table
from .report69 import archive
from pathlib import Path
import torch,numpy as np,sys

STAGE="bank252a"
SHA="81d6be25372c4dccc1f8fde1b7629f4402e9e181c7c0c37b98348a6b00fff7d1"
from . import fixed252 as r
BRANCHES=("analytic","spectral")
METHODS=(f.a,r)
NAMES=(f.a.NAMES,r.VIEW)


def panels(i):
    for j in range(data.BLOCKS):yield f"Dev{i}_{j}",i
    for k in d.PARTS:yield k,i


def source(home,k,i,labels=False):
    if k.startswith("Dev"):
        j=int(k.split("_")[1])
        assert k==f"Dev{i}_{j}"and 0<=j<data.BLOCKS
        folder=home/data.STAGE
        assert ar.stamp(folder/"checks.csv")==SHA
        v=rep.read(folder/"checks.csv")[data.BLOCKS*i+j]
        assert int(v["group"])==i and int(v["shard"])==j
        arrays=ar.load(data.file(folder,i,j),v["sha"])
        out=tuple(torch.as_tensor(arrays[key],device="cuda")for key in ("h","q"))
        if labels:return (*out,torch.as_tensor(arrays["y"],device="cuda"))
        return out
    assert not labels
    return tuple(t[i::8].contiguous()for t in d.get(home,k,14))


def path(root,k,i):return root/f"{k}_{i}.npz"


def compute(h,q,branch,func):
    errors=[]
    start=d.b.clock("cuda")
    # One fixed microbatch shape (including the tail) on the cluster.
    # No method pools recordings. Test this with changed neighbors.
    size=8
    def fixed(u,v):
        k=len(u)
        if k<size:
            u=torch.cat([u,u[-1:].expand(size-k,-1)])
            v=torch.cat([v,v[-1:].expand(size-k,-1,-1)])
        if func==r:z,t=r.solve(u,v,64,batch=size)
        else:z,t=f.a.engine.solve(u,v,64,batch=size)
        return z[:k],t[:k]
    pred,info=tuple(torch.cat(u)for u in zip(*[fixed(x,y)for x,y in zip(h.split(size),q.split(size))]))
    ok=torch.ones(len(h),device=h.device,dtype=torch.bool)
    assert pred.size(2)==len(NAMES[BRANCHES.index(branch)])and pred.isfinite().all()and info.isfinite().all()
    assert len(errors)==int((~ok).sum()),(branch,len(errors))
    return (pred,info,ok),dict(seconds=d.b.clock("cuda")-start,failed=len(errors),exceptions=errors)


@torch.no_grad()
def run(root,home,i):
    d.b.timecheck()
    for index,(k,_)in enumerate(panels(i)):
        name=path(root,k,i)
        tag=name.with_suffix(".json")
        if tag.is_file():
            assert ar.stamp(name)==ar.get(tag)["sha"]
            continue
        h,q=source(home,k,i)
        stats={}
        rows={}
        for key,func in zip(BRANCHES,METHODS):
            vals,timing=compute(h,q,key,func)
            stats[key]=timing
            for field,a in zip(("pred","info","valid"),vals):rows[key+"_"+field]=a.cpu().numpy()
        sha=save(name,**rows)
        ar.put(tag,dict(key=k,index=i,count=len(h),times=stats,sha=sha,development=SHA,reserve=d.KEY))
        print("done",k,index,len(h),round(sum(r["seconds"]for r in stats.values()),3),
              sum(r["failed"]for r in stats.values()),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    rows=[]
    files={}
    for i in range(8):
        for k,_ in panels(i):
            fn=path(root,k,i)
            t=fn.with_suffix(".json")
            r=ar.get(t)
            assert r["development"]==SHA and r["reserve"]==d.KEY and (r["key"],r["index"])==(k,i)
            assert ar.stamp(fn)==r["sha"]
            files[fn.name]=dict(sha=r["sha"],metadata=ar.stamp(t))
            for key in BRANCHES:
                row=r["times"][key]
                rows.append(dict(panel=k,slot=i,branch=key,n=r["count"],seconds=row["seconds"],failed=row["failed"]))
    table(root/"stats.csv",rows)
    ar.put(root/"sealed.json",dict(files=files,branches=BRANCHES,names=NAMES,development=SHA,reserve=d.KEY))
    print("locked",ar.stamp(root/"sealed.json"),"errors",sum(v["failed"]for v in rows))
    archive(home,root,["stats.csv","sealed.json"],"pack252_")


def read(home,k,i,doc):
    fn=path(home/STAGE,k,i)
    a,meta=f.p.z.checked(fn,doc["files"][fn.name])
    assert (meta["key"],meta["index"])==(k,i)
    return {key:{field:torch.as_tensor(a[key+"_"+field],device="cuda")for field in ("pred","info","valid")}for key in BRANCHES}


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
