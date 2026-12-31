"""Field-specific checks for directional transfer on development studies."""
from pathlib import Path
import sys,time
import torch,numpy as np
from . import choose_dev80 as study,design80 as d
from .registry import ar,table


def compute(x,p,g):
    f=x["out"]
    y=d.ctr(x["y"])
    u=x["scale"]
    # Derivative of target and exterior errors along the candidate
    # segment. Negative means that introducing transfer helps.
    base=f[:,:,4,0]
    target=y/u[...,None]
    delta=f[:,:,0,0]-base
    dp=lambda a,b:(a*b).mean(-1)
    slope=dp(delta,target-base)/d.rms(target-base)
    amp=dp(delta,delta)
    truth=d.rms(target-base)-d.rms(target-base-delta)
    meta=x["signal"]
    err=x["errors"]
    x0=x["context"]
    data={}
    for k,n in enumerate(("vx","vy","noise0","noise1","noise2","coherence","direction")):
        data[n]=meta[:,k,None].expand_as(slope)
    for k,n in enumerate(("level","acc","pilot","delay","dot","rho","tail","mtail","atail",
                          "rough","midrough","shift")):data[n]=x0[:,:,k if k<11 else 22]
    data["rate"]=data["shift"].abs()
    data["localized"]=x0[:,:,26]
    data["smooth"]=x0[:,:,23]
    data["activity"]=x0[:,:,27]
    data["spread"]=x0[:,:,28]
    data["dynamics"]=x0[:,:,31]
    data["hist"]=(err[:,:,4,0,0]-err[:,:,0,0,0])
    data["nearby"]=(err[:,:,4,0,1]-err[:,:,0,0,1])
    data["gap"]=err[:,:,0,0,2]
    data["gain"]=err[:,:,0,0,3]
    data["size"]=err[:,:,0,0,4]
    data["esc"]=err[:,:,0,0,5]
    data["unc"]=x["variance"][:,0,0,None].expand_as(slope)
    data["weight"]=u
    field=study.model(x)[0]*u.flatten()[None,:,None,None]
    field=field.unflatten(1,u.shape)
    a=field[0,:,:,1]
    b=field[4,:,:,1]
    ea=d.rms(y-a)
    eb=d.rms(y-b)
    change=eb-ea
    data["impact"]=change
    data["magnitude"]=d.rms(a-b)
    data["slope"]=slope
    data["delta"]=amp
    data["target"]=d.rms(y)
    data["direct"]=truth
    data["raw"]=ea
    data["static"]=eb
    data["asset"]=d.rms(y-field[4,:,:,4])
    data["joint"]=d.rms(y-field[0,:,:,4])
    rows=[]
    denom=d.rms(y).sum()
    for k,z in data.items():
        assert z.shape==slope.shape
        avg=((z.clamp(-30.,30.)*d.rms(y)).sum()/denom).item()
        rows.append(dict(p=p,g=g,field=k,mean=float(z.mean()),median=float(z.median()),weighted=avg,
                         p10=float(torch.quantile(z,.10)),p90=float(torch.quantile(z,.9)),
                         total=float(z.sum()),target=float(denom)))
    return rows


if __name__=="__main__":
    dest,path,folder=sys.argv[1:]
    torch.set_num_threads(3)
    result=[]
    for (p,g),x in study.rows(Path(folder),"cpu").items():
        r=compute(x,p,g)
        result+=r
        keys=("noise1","coherence","direction","dot","rho","rough","rate","activity","hist","nearby","gap","gain","size","unc")
        print(p,g," ".join("%.3f"%v["weighted"]for v in r if v["field"]in keys),
              "gain","%.5f"%(next(v["total"]/v["target"]for v in r if v["field"]=="impact")),flush=True)
    table(Path(dest)/"describe.csv",result)
    print("end")
