"""Optimize a smooth acoustic coefficient against exterior-only propagation tests."""
from pathlib import Path
import sys,math
import numpy as np
import torch
from torch.nn import functional as F
from . import sound363 as w
from .mesh303 import tick
from .registry import ar,table,save
from .report69 import archive
ROOT="learn364a"
LOCK="ab58e70f131313c096cc5eada8218d15d142d8c462c0fc4c62eea7985df54185"
STAGES=((5,60,.09),(12,80,.055),(32,100,.035),(66,120,.018),(128,120,.009))
BATCH=16
def basis(home,m):
    p=home/w.ROOT/"sealed.json"
    assert ar.stamp(p)==LOCK
    a=ar.get(p)["bases"][m]
    f=p.parent/a["path"]
    assert a["m"]==m and ar.stamp(f)==a["sha"]
    with np.load(f,allow_pickle=False)as g:U=torch.from_numpy(g["base"]).cuda()
    return U.contiguous()

def shortwave(v,n):
    return F.interpolate(v,size=(n,n),mode="bicubic",align_corners=False)
def vmap(v):
    return 1400.+2600.*torch.sigmoid(shortwave(v,128))
def invmap(c):
    return torch.logit(((c-1400.)/2600.).clamp(.002,.998))
def draw(n,g,stage,mode,prior):
    x=torch.randn(n,1,64,64,device="cuda",generator=g)
    r=(7,5,3,1,1)[stage]
    if r>1:
        x=F.avg_pool2d(x,r,1,r//2)*r
    # Half the probes are spatially localized impulses.
    j=torch.randint(0,4096,(n,1),generator=g,device="cuda")
    x[n//2:]=0.
    x=x.flatten(1)
    x[n//2:].scatter_(1,j[n//2:],1.)
    idx=torch.randint(0,3000,(n//2,),generator=g,device="cuda")
    if mode=="prior":
        assert len(prior)==3000
        x[:n//2]=prior[idx]
    return F.normalize(x,dim=1)*8.
def energy(y,U):
    # Exact derivative including columnwise normalization for P=U' U.
    r=y-(y@U.T)@U
    d=y.square().sum(1,keepdim=True).clamp_min(1.e-12)
    err=r.square().sum(1,keepdim=True)/d
    a=2./len(y)*(r-(r@U.T)@U-y*err)/d
    return err.mean(),a
def fit(m,mode,home,root,slot):
    tic=w.warm()
    wave=w.Wave()
    U=basis(home,m)
    X=w.exemplars(home,m) if mode=="prior" else None
    if mode=="scramble":
        perm=torch.randperm(128,generator=torch.Generator().manual_seed(5183))
        U=U.reshape(-1,128,128)[:,:,perm].flatten(1).contiguous()
    g=torch.Generator(device="cuda").manual_seed(918317)
    probe=draw(64,g,4,"iid",None)
    # Scalar fit on a fixed set of probes. No validation image is used.
    candidates=[]
    for c in range(1500,3951,150):
        a=torch.full((1,1,128,128),float(c),device="cuda")
        y,_=wave.forward(probe,w.coefficient(a))
        candidates.append((float(energy(y,U)[0]),c))
    start,c0=min(candidates)
    c=torch.full_like(a,float(c0))
    log=[]
    for j,(sz,n,lr)in enumerate(STAGES):
        v=shortwave(invmap(c),sz).detach().requires_grad_(True)
        opt=torch.optim.Adam([v],lr=lr)
        for it in range(n):
            opt.zero_grad(set_to_none=True)
            coef=vmap(v)
            alpha=w.coefficient(coef)
            x=draw(BATCH,g,j,mode,X)
            y,tape=wave.forward(x,alpha.detach(),True)
            objective,d=energy(y,U)
            _,dc=wave.adjoint(d,alpha.detach(),tape)
            del tape
            tv=sum(torch.diff(v,dim=q).square().mean()for q in (2,3))
            obj=(alpha*dc).sum()+.0002*tv
            obj.backward()
            opt.param_groups[0]["lr"]=lr*(.1+.9*.5*(1+math.cos(math.pi*it/n)))
            opt.step()
        c=vmap(v).detach()
        y,_=wave.forward(probe,w.coefficient(c))
        score=float(energy(y,U)[0])
        assert math.isfinite(score)
        log.append(dict(m=m,method=mode,stage=j,size=sz,steps=n,start=start,initial=c0,
                       objective=score,mean=float(c.mean()),spread=float(c.std()),
                       min=float(c.min()),max=float(c.max()),seconds=tick()-tic))
        print("stage",slot,j,round(score,6),round(tick()-tic,1),flush=True)
    f=root/f"speed{slot}.npz"
    tag=save(f,c=c.cpu().numpy())
    ar.put(root/f"stage{slot}.json",dict(slot=slot,m=m,method=mode,log=log,path=f.name,sha=tag,grid=candidates))
    print("end",slot,round(tick()-tic,1),flush=True)
JOBS=[(m,k)for k in ("iid","prior")for m in range(3)]+[(0,"scramble"),(2,"scramble")]
def summary(root,home):
    rows=[];grids=[];items=[]
    for i,(m,k)in enumerate(JOBS):
        a=ar.get(root/f"stage{i}.json")
        assert a["slot"]==i and a["m"]==m and a["method"]==k
        assert ar.stamp(root/a["path"])==a["sha"]
        for loss,c in a["grid"]:grids.append(dict(m=m,method=k,c=c,loss=loss))
        rows+=a["log"]
        items.append(dict(m=m,method=k,sha=a["sha"],path=a["path"],c0=rows[-1]["initial"]))
        print(i,k,m,*[round(rows[-1][b],5)for b in ("start","objective","mean","spread","seconds")])
    table(root/"stages.csv",rows)
    table(root/"grids.csv",grids)
    ar.put(root/"sealed.json",dict(data=LOCK,items=items,grid=ar.stamp(root/"grids.csv"),run=ar.stamp(root/"stages.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["stages.csv","grids.csv","sealed.json"],"pack364_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:fit(*JOBS[int(job)],home,root,int(job))
