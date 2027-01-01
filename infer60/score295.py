"""H295. Retrospective mechanism diagnostics. No tuning on any score."""
import sys,numpy as np,torch
from pathlib import Path
from . import job294 as j
from .registry import ar,table
from .report69 import archive
STAGE="assess295a"
f=j.f


def collect(home,k,doc):
    rows=[]
    for i in range(8):
        y,age=j.fields(home,k,i)
        yy=f.ctr(y)
        ii=[]
        for b in j.K:
            path=j.file(home/j.STAGE,k,b,i)
            x=ar.load(path,doc["shards"][path.name])
            a,z=[torch.as_tensor(x[t],device=y.device)for t in ("pred","info")]
            ii.append((a,z))
        coeff,aux=[torch.stack(x,2)for x in zip(*ii)]
        rows.append((yy,age,coeff,aux))
    return tuple(torch.cat(x)for x in zip(*rows))


def audit(k,y,time,p,t):
    n=len(y)
    q=y.norm(dim=-1)
    mass=q.sum()
    estimates=[]
    r=torch.Generator(device=y.device).manual_seed(6632)
    ix=torch.randint(n,(5000,n),device=y.device,generator=r)
    # One index resamples both requests and every method together.
    w=torch.zeros((len(ix),n),dtype=y.dtype,device=y.device)
    w.scatter_add_(1,ix,torch.ones_like(ix,dtype=y.dtype))
    den=w@q.sum(1)
    for h,b in enumerate(j.K):
        info=t[:,:,h]
        for method in range(2):
            u=p[:,:,h,:,(method),:]
            reports=[]
            for idx,name in enumerate(f.LABELS):
                v=u[:,:,idx]
                err=(v-y).norm(dim=2)
                sign=(v*y).sum(2)
                norm=v.norm(dim=2).clamp_min(1.e-26)
                angle=sign/(q.clamp_min(1.e-26)*norm)
                shrink=sign.clamp_min(0.)/norm.square()
                perf=(v*shrink[...,None]-y).norm(dim=2)
                reports.append(err.sum(1))
                gap=(info[:,:,idx,6]-time).abs()
                rec=dict(panel=k,kind="synthetic"if k in j.INDEX else"reopened",n=n,k=b,
                         read="step"if not method else"law",arm=name,error=float(err.sum()/mass),
                         control=1.,useful=float((err<q).double().mean()),cosine=float(angle.mean()),
                         positive=float((sign>0.).double().mean()),normratio=float(norm.sum()/mass),
                         oracle_scale=float(perf.sum()/mass),hit=float((gap==0).double().mean()),mae=float(gap.double().mean()))
                rec.update({name:float(info[:,:,idx,i].mean())for i,name in enumerate(f.INFO)})
                estimates.append(rec)
            mat=torch.stack(reports,1)
            d=w@(mat-mat[:,:1])/den[:,None]
            ci=torch.quantile(d,torch.tensor([.025,.975],device=d.device,dtype=d.dtype),dim=0)
            for idx,t0 in enumerate(estimates[-len(f.LABELS):]):
                t0.update(gain_joint=float((mat[:,idx]-mat[:,0]).sum()/mass),low=float(ci[0,idx]),high=float(ci[1,idx]))
    return estimates


def run(root,home,i,key):
    tag=home/j.STAGE/"sealed.json"
    assert ar.stamp(tag)==key
    doc=ar.get(tag)
    for k in j.PANELS[i::8]:
        rows=audit(k,*collect(home,k,doc))
        ar.put(root/(k+".json"),rows)
        print(k,[round(r["error"],4)for r in rows if r["arm"]in ("Joint","NoCurl") and r["read"]=="step"])
    print("end",i,flush=True)


def seal(root,home,key):
    rows=[]
    for k in j.PANELS:rows+=ar.get(root/(k+".json"))
    table(root/"mechanism.csv",rows)
    for k in j.PANELS:
        z=[r for r in rows if r["k"]==7 and r["panel"]==k and r["read"]=="step"]
        winner=min(z,key=lambda t:t["error"])
        print(k," ".join("%.4f"%x["error"]for x in z[:3]),winner["arm"],round(winner["error"],4),
               round(z[0]["hit"],3),round(z[0]["positive"],3))
    ar.put(root/"sealed.json",dict(source=key,report=ar.stamp(root/"mechanism.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["mechanism.csv","sealed.json"],"pack295_")


if __name__=="__main__":
    name,home,i,key=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(home),key)
    else:run(Path(name),Path(home),int(i),key)
