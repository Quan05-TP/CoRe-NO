"""Exploratory instrument diagnostic after H73 prediction and scoring.

Use the very same query times. Every directional shell and lag is a
diagnostic of the data, not an eligible H73 forecast or policy.
"""
from pathlib import Path
import sys
import torch,numpy as np
from .inspect73 import samples,R,KEYS
from . import score73 as s,measure73 as m
from .registry import ar,table
from .report69 import archive
from .report import read
from reach53.budget import configure
from reach53.aperture import CORE

STEPS=(1,2,4,8,16,32,64)
DIST=(1,2,4,6,8,12,16,20,24,32,48)
LAG=(0,1,2,3,4,6,8,12,16,24)


def remove(x):return x-x.mean(-1,True)


def axes(device):
    k=torch.arange(4,dtype=torch.double,device=device)
    a=torch.cos(torch.pi*(k[None,:]+.5)*k[:,None]/4.)/2**.5
    a[0]=.5
    dct=torch.kron(a,a)
    torch.testing.assert_close(dct@dct.T,torch.eye(16,device=device,dtype=torch.double))
    return dct


def inner_corr(a,b):
    # Normalize pooled alignment, keeping the leading direction index.
    x=(a*b).sum((-3,-2,-1))
    u=a.square().sum((-3,-2,-1))
    v=b.square().sum((-3,-2,-1))
    return x/(u*v).sqrt().clamp_min(1.e-60)


def gather(z,offsets,t):
    u=torch.as_tensor(offsets,device=z.device)
    c=torch.as_tensor(CORE,device=z.device)
    j,k=(u[:,None]+c+R).unbind(-1)
    return z[:,t[:,None,None],j,k].permute(2,0,1,3).double()


def shell(d):return [(d,0),(-d,0),(0,d),(0,-d),(d,d),(d,-d),(-d,d),(-d,-d)]


def energy(out,ctx,y,prev):
    d=axes(y.device)
    a=(y@d.T).square().mean((0,1,2))
    b=a[1:].sum()
    c=a.sum()
    x=remove(y)
    near=remove(prev)
    assert c>0 and b>0
    # First axis is not a population claim. Overlap of successive
    # increments alone gives lag-one correlation of -0.5 for white levels.
    q=x.reshape(-1,4,4)
    horiz=2*(q[:,:,1:]*q[:,:,:-1]).sum()/(q[:,:,1:].square().sum()+q[:,:,:-1].square().sum())
    vert=2*(q[:,1:]*q[:,:-1]).sum()/(q[:,1:].square().sum()+q[:,:-1].square().sum())
    items=dict(rms=(c/16).sqrt(),contrast=(b/16).sqrt(),fraction=b/c,
        low=(a[1]+a[4])/b,medium=(a[5]+a[2]+a[8])/b,
        lag1=inner_corr(x,near).squeeze(),horizontal=horiz,vertical=vert)
    for j,t in enumerate(a):items[f"mode{j}"]=t/c
    out.append(dict(ctx,**{k:float(t)for k,t in items.items()}))


@torch.no_grad()
def run(home,i,job):
    configure()
    src,z=samples(home,i)
    book,_,_=s.packs(home,src,KEYS[src])
    name=next(iter(book.values()))["name"]
    q=i%4
    assert z.isfinite().all()
    e=[];sp=[];torr=[]
    positions=[xy for d in DIST for xy in shell(d)]
    for p in STEPS:
        x=z[:,::p]
        if x.size(1)<32:continue
        t=torch.arange(28,x.size(1),8,device=z.device)
        ctx=dict(record=name,quarter=q,stride=p,queries=9*len(t))
        def core(at):return gather(x,[(0,0)],t-at)
        a,b,c=core(0),core(1),core(2)
        y=a-b
        if p in (1,4 if src=="Guided"else 16):
            for g in m.GAPS:
                row=book[m.tag(name,p,g)]
                idx=[j for j,r in enumerate(row["locations"])if r[0]==q]
                assert len(idx)==9
                actual=m.get(home,book,name,p,g,"answer")[idx]
                np.testing.assert_array_equal(y[0].cpu().numpy(),actual)
        energy(e,dict(ctx,basis="Level"),a,b)
        energy(e,dict(ctx,basis="Change"),y,b-c)
        for lag in LAG:
            l=core(lag)
            r=core(lag+1)
            v=gather(x,positions,t-lag)
            u=v-gather(x,positions,t-lag-1)
            for mode,ref,local,other in (("Level",a,l,v),("Change",y,l-r,u)):
                ref=remove(ref)
                h=inner_corr(ref,remove(other))
                mean=inner_corr((a if mode=="Level"else y).mean(-1,True),other.mean(-1,True))
                xy=torch.stack((h,mean),1).cpu().numpy().reshape(len(DIST),8,2)
                desc=dict(ctx,lag=lag,basis=mode)
                torr.append(dict(desc,same=float(inner_corr(ref,remove(local)))))
                for d,table0 in zip(DIST,xy):
                    sp.append(dict(desc,distance=d,avg=table0[:,0].mean(),
                         avg_abs=np.abs(table0[:,0]).mean(),peak=np.abs(table0[:,0]).max(),
                         mean_level=table0[:,1].mean(),**{f"dir{k}":v for k,v in enumerate(table0[:,0])}))
        print("complete",src,q,p,flush=True)
    for k,data in (("energy",e),("spatial",sp),("temporal",torr)):
        table(home/job/(k+str(i)+".csv"),data)
    print("end",i,flush=True)


def collect(home,job):
    folder=home/job/"tables"
    files=[]
    for key in ("energy","spatial","temporal"):
        rows=[r for i in range(8)for r in read(home/job/(key+str(i)+".csv"))]
        table(folder/(key+".csv"),rows)
        files.append(key+".csv")
        if key=="energy":
            for record in sorted({r["record"]for r in rows}):
                for p in STEPS:
                    sel=[r for r in rows if r["record"]==record and int(r["stride"])==p and r["basis"]=="Change"]
                    if not sel:continue
                    assert len(sel)==4
                    print(record,p,*[round(np.mean([float(r[k])for r in sel]),5)
                         for k in ("fraction","low","horizontal","vertical","lag1")],flush=True)
    archive(home,folder,files,"scales73_")


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    if i=="collect":collect(Path(path),job)
    else:run(Path(path),int(i),job)
