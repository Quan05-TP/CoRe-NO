"""H267. Symbol-based observation-only inverse computation, with separate folds.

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

STAGE="bank267a"
SHA="81d6be25372c4dccc1f8fde1b7629f4402e9e181c7c0c37b98348a6b00fff7d1"
from . import symbol267 as r
BRANCHES=("symbol",)
METHODS=(r,)
NAMES=(r.NAMES,)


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
    pred,info=func.solve(h,q)
    ok=torch.ones(len(h),device=h.device,dtype=torch.bool)
    assert pred.size(2)==len(NAMES[BRANCHES.index(branch)])and pred.isfinite().all()and info.isfinite().all()
    assert len(errors)==int((~ok).sum()),(branch,len(errors))
    return (pred,info,ok),dict(seconds=d.b.clock("cuda")-start,failed=len(errors),exceptions=errors)


@torch.no_grad()
def run(root,home,i):
    from .compare266 import wait
    wait(home,i,"direct265a")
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
    if not (root/"stats.csv").exists():table(root/"stats.csv",rows)
    if not (root/"sealed.json").exists():ar.put(root/"sealed.json",dict(files=files,branches=BRANCHES,names=NAMES,development=SHA,reserve=d.KEY))
    else:assert ar.get(root/"sealed.json")["files"]==files
    print("locked",ar.stamp(root/"sealed.json"),"errors",sum(v["failed"]for v in rows))
    scores=[]
    for i in range(8):
        avg=[]
        den=[]
        corr=[]
        for j in (24,25):
            k=f"Dev{i}_{j}"
            fn=path(root,k,i)
            a=ar.load(fn,files[fn.name]["sha"])
            pred=a["symbol_pred"]
            g=a["symbol_info"]
            v=rep.read(home/data.STAGE/"checks.csv")[data.BLOCKS*i+j]
            y=ar.load(data.file(home/data.STAGE,i,j),v["sha"])["y"]
            norm=lambda x:np.linalg.norm(x-x.mean(-1,keepdims=True),axis=-1)
            avg.append(norm(pred-y[:,:,None]).sum((0,1)))
            den.append(norm(y).sum())
            corr.append(g)
        ratios=sum(avg)/sum(den)
        z=np.concatenate(corr)
        for name,score in zip(NAMES[0],ratios):
            scores.append(dict(group=data.GROUPS[i],method=name,error=score,speed=z[...,14].mean(),
                pilot=z[...,3].mean(),penalty=z[...,7].mean()))
        print("dev",i,NAMES[0][ratios.argmin()],round(ratios.min(),6),round(ratios[0],6),flush=True)
    table(root/"dev.csv",scores)
    archive(home,root,["stats.csv","sealed.json","dev.csv"],"pack267_")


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
