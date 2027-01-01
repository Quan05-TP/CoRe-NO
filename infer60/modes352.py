"""Geometry-aware wave correction. Calibrate the data term on disjoint sources."""
from pathlib import Path
import time,sys
import numpy as np
import torch
from .linear348 import load,warm,resize,reduce,factors,spec,error
from .project349 import View,frame,prox
from .registry import ar,table,save
from .mesh303 import tick
from .report69 import archive
ROOT="modes352a"

def fit(home,m,j):
    if j==4:return frame(home,m)
    k=torch.arange(9000,device="cuda")
    ids=(k//2250)!=j
    src=reduce(load(home,m,"train","y")[ids].double(),resize())
    _,B,_=factors(src,load(home,m,"train","x")[ids].double())
    l,Q=spec(B@B.T)
    return B,Q,l

def process(root,home,m,fold):
    fn=f"m{m}_f{fold}"
    train=fold<4
    sel=slice(2250*fold,2250*(fold+1))if train else slice(None)
    x,y=(load(home,m,"train"if train else "dev",k)[sel]for k in "xy")
    start=tick()
    pack=fit(home,m,fold)
    operator=tick()-start
    B,Q,l=pack
    v=View(pack,1e-8)
    u=v.measure(x)
    base=next(prox(v,u,True,0.,(256,)))[1]
    w=View(pack,1.e-10)
    hw=w.measure(x)
    shrunk=next(prox(w,hw,True,.001,(64,)))[1]
    h=View(pack,1e-12)
    high=h.measure(x)
    vmap=v.variance()
    # Range images, a prior reconstruction, an adjoint image and the residual at a
    # lower damping are all available to every method.
    weak=h.back(high,False)
    residual=w.back(hw-v.latent(base)@w.G,False)
    a=torch.stack([base,shrunk,weak,residual],1).reshape(-1,4,128,128)
    # Use two scales: reliability near 1e-8 for defining a gradient, 1e-6 for locking corrections.
    coarse=View(pack,1e-6)
    hu=coarse.measure(x)
    bad=(hu-v.latent(base)@coarse.G)
    smooth=coarse.G
    # Soft posterior support determined by damping. No use of labels in inference.
    bank=torch.stack([smooth,v.G])
    rhs=torch.stack([bad,u-v.latent(base)@v.G],1)
    elapsed=tick()-start
    assert torch.isfinite(a).all()and torch.isfinite(rhs).all()
    stats=None
    if y is not None:
        stats=error(base,y)
    arrays=dict(f=a.half(),u=u,diag=vmap,bank=bank,rhs=rhs)
    path=fn+".npz"
    sha=save(root/path,**{k:q.cpu().numpy()for k,q in arrays.items()})
    result=dict(m=m,fold=fold,path=path,sha=sha,seconds=elapsed,operator=operator,
                mean=stats["mean"],ratio=stats["ratio"],n=len(x))
    print("made",m,fold,round(result["mean"],5),round(elapsed,2),flush=True)
    return result
def summary(root,home):
    allfiles=[v for j in range(8)for v in ar.get(root/f"job{j}.json")["rows"]]
    assert all(ar.stamp(root/v["path"])==v["sha"]for v in allfiles)
    assert len({v["path"]for v in allfiles})==len(allfiles)==15
    table(root/"quality.csv",allfiles)
    ar.put(root/"sealed.json",dict(shards=allfiles))
    print("locked",ar.stamp(root/"sealed.json"))
    print("fit/total",sum(v["operator"]for v in allfiles),sum(v["seconds"]for v in allfiles))
    archive(home,root,["quality.csv","sealed.json"],"pack352_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:
        start=warm()
        i=int(job)
        rows=[process(root,home,j%3,j//3)for j in range(i,15,8)]
        ar.put(root/f"job{i}.json",dict(rows=rows))
        print("end",i,tick()-start,flush=True)
