"""H297. Post-hoc signed change recovery and baseline-relative risk."""
import torch,numpy as np,sys
from pathlib import Path
from . import score292 as s,predict296 as z
from .registry import ar,table
from .report69 import archive
from .design80 import ctr
STAGE="compare297a"


def norm(x):return x.norm(dim=-1)


def metrics(k,label,pred,y,reference):
    vals=[]
    idx=torch.Generator(device=y.device).manual_seed(867)
    index=torch.randint(len(y),(10000,len(y)),generator=idx,device=y.device)
    weights=y.new_zeros((len(index),len(y)))
    weights.scatter_add_(1,index,torch.ones_like(index,dtype=y.dtype))
    for part,fn in [("native",lambda x:x),("shape",ctr),("level",lambda x:x.mean(-1,True))]:
        target=fn(y)
        nm=norm(target)
        npred=fn(pred)
        err=norm(npred-target[:,:,None])
        baseline=norm(fn(reference)-target)
        delta=(baseline[:,:,None]-err).sum(1)
        sample=(weights@delta)/(weights@nm.sum(1,True))
        bounds=torch.quantile(sample,y.new_tensor([.025,.975]),dim=0)
        for i,name in enumerate(label):
            vals.append(dict(panel=k,part=part,model=name,error=float(err[:,:,i].sum()/nm.sum()),
                       beats_zero=int((err[:,:,i]<nm).sum()),requests=nm.numel(),base=float(baseline.sum()/nm.sum()),
                       gain=float(delta[:,i].sum()/nm.sum()),low=float(bounds[0,i]),high=float(bounds[1,i]),
                       beats_best=int((err[:,:,i]<baseline).sum())))
    return vals


def project(base,bank,keep,delta,steps=192):
    # Conditional uniform gain relative to base in squared Euclidean loss.
    # Each admissible latent truth is in at least one relative error ball.
    eps=1.e-32
    n=base.shape[0]
    ids=torch.arange(n,device=base.device)
    a=(1.-delta.square()).clamp_min(1.e-14)
    legal=(delta<.999999)&(norm(bank).masked_fill(~keep,torch.inf).amin(1)>0.)
    u=bank/a[:,None,None]-base[:,None]
    r=norm(bank)*delta[:,None]/a[:,None]
    scale=(norm(u)+r).masked_fill(~keep,0.).amax(1).clamp_min(eps)
    u=u/scale[:,None,None]
    r=r/scale[:,None]
    def support(x):
        direction=x/norm(x)[:,None].clamp_min(eps)
        score=(u*direction[:,None]).sum(2)-r
        j=score.masked_fill(~keep,torch.inf).argmin(1)
        return u[ids,j]-r[ids,j,None]*direction
    j=(norm(u)-r).masked_fill(~keep,torch.inf).argmin(1)
    x=u[ids,j]*(1.-r[ids,j]/norm(u[ids,j]).clamp_min(eps)).clamp_min(0.)[:,None]
    for it in range(steps):
        d=support(x)-x
        alpha=(-(d*x).sum(1)/d.square().sum(1).clamp_min(eps)).clamp(0.,1.)
        x=x+d*alpha[:,None]
    low=(x*support(x)).sum(1)
    gain=2.*low-x.square().sum(1)
    act=legal&(gain>1.e-13)
    v=torch.where(act[:,None],base+x*scale[:,None],base)
    return v,act,gain.clamp_min(0.)*act*scale.square(),(x.square().sum(1)-low).clamp_min(0.)


def compare(k,v,x,y):
    z0=ctr(v["bank"].flatten(0,1))
    mask=x["keep"].flatten(0,1)
    delta=x["state"][...,5].flatten()
    y=ctr(y.flatten(0,1))
    ref=ctr(x["pred"].flatten(0,1))
    nm=norm(y)
    valid=(norm(z0-y[:,None]).masked_fill(~mask,torch.inf).amin(1)<=delta*nm)&(delta<1.)&(nm>0)
    rows=[]
    for j in (None,1,0,4,8,11,18):
        base=torch.zeros_like(y)if j is None else ref[:,j]
        label="zero"if j is None else s.cone.NAMES[j]
        v0,on,gap,eps=project(base,z0,mask,delta)
        err=norm(v0-y)
        old=norm(base-y)
        better=err<old
        u=old.square()-err.square()
        fail=(gap-u)>1.e-10*(nm.square()+old.square())
        assert not (fail&valid&on).any()
        rows.append(dict(panel=k,reference=label,requests=len(y),changed=int(on.sum()),
           adequate=int(valid.sum()),adequate_changed=int((valid&on).sum()),successful=int((on&better).sum()),
           failure=int((on&~better).sum()),violation=int((valid&on&fail).sum()),exceed=int((on&fail).sum()),
           maxgap=float(eps.max()),baseline=float(old.sum()/nm.sum()),error=float(err.sum()/nm.sum()),
           guaranteed_fraction=float(gap.sum()/nm.square().sum())))
    return rows


@torch.no_grad()
def run(root,home,i,key):
    for k in s.d.PARTS[i::8]:
        docs,names=s.validate(home)
        q=z.read(home,k,z.m.load(home/z.STAGE,key))
        v=s.var.read(home,k,docs[s.var.STAGE])
        x=s.cone.read(home,k,docs[s.cone.STAGE])
        y=s.observations(home,k,docs)
        rows=metrics(k,z.NAMES,q["pred"],y,q["pred"][:,:,5])
        audit=compare(k,v,x,y)
        ar.put(root/(k+".json"),dict(native=rows,projection=audit))
        print(k,round(rows[5]["error"],7),min(r["error"]for r in rows[:16]),flush=True)
    print("end",i,flush=True)


def seal(root,home,key):
    files=[]
    for part in ("native","projection"):
        rows=[]
        for k in s.d.PARTS:rows+=ar.get(root/(k+".json"))[part]
        files.append(part+".csv")
        table(root/files[-1],rows)
        for r in rows:
            if part=="native":
                if r["part"]=="native"and r["model"]in ("Level_Physical","Level_TightFull","Level_Robust","Level_History"):
                    print(r["panel"],r["model"],round(r["error"],7),r["beats_zero"])
            else:print(r["panel"],r["reference"],r["changed"],r["successful"],round(r["error"],7))
    ar.put(root/"sealed.json",dict(source=key,artifacts={p:ar.stamp(root/p)for p in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack297_")


if __name__=="__main__":
    name,path,i,key=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path),key)
    else:run(Path(name),Path(path),int(i),key)
