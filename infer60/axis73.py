"""Axis control, **post-score**. Interventions use 27+48 readings.
No H73 prediction or observation rule is changed by this analysis.
"""
import sys
from pathlib import Path
import numpy as np,torch
from reach53.budget import configure
from reach53.aperture import design,CORE
from . import score73 as s,measure73 as m
from .inspect73 import R,samples,KEYS
from .scales73 import remove,gather
from .registry import table,ar
from .report import read
from .report69 import archive

NAMES=("Axis0","Axis1")
SETTINGS=("Aligned","Shift","Lag","Far","Reverse")
OFFSETS=(-2,-1,0,1)
REG=(0.,.125,.25,.5,1.)


def arrays(g,j,kind):
    assert g in m.GAPS and j in (0,1)
    pilot=design(g)[0,:27].copy()
    cells=[]
    for k,l in enumerate(OFFSETS):
        # Each coordinate views the same three stations per side on both
        # sides. For an intervention on alignment translate the four lines.
        if kind=="Shift":l+=8
        if kind=="Reverse":l=OFFSETS[-1-k]
        dist=(40,41,42)if kind=="Far"else (g+3,g+5,g+6)
        for d in dist:
            for side in (-d,d-1):
                pt=(l,side)if j==0 else (side,l)
                for t in ((-5,-4)if kind=="Lag"else (-1,0)):
                    cells.append((*pt,t))
    cells=np.asarray(cells)
    alladdr=np.vstack((pilot,cells))
    assert len(set(map(tuple,alladdr)))==len(alladdr)==75
    assert np.max(np.abs(alladdr[:,:2]+.5),axis=-1).min()>=g+1.5
    assert alladdr[:,2].max()<=0 and alladdr[:,2].min()>=-5
    return cells


def contrast(z,addr,times):
    i,j,k=torch.as_tensor(addr,device=z.device).T
    x=z[:,times[:,None]+k,i+R,j+R].double()
    return x.unflatten(-1,(4,6,2)).diff().squeeze(-1)


def metrics(pred,true):
    def norm(q):return q.square().mean(-1).sqrt().sum(-1)
    data=torch.stack((norm(pred-true),norm(true),norm(pred),
               (pred*true).mean(-1).sum(-1),pred.square().mean(-1).sum(-1),
               true.square().mean(-1).sum(-1)),-1)
    return data


def drop(z,j):
    x=z.unflatten(-1,(4,4))
    return (x-x.mean(-1 if j==0 else -2,True)).flatten(-2)


def extend(x,j):
    return (x[...,None]if j==0 else x[...,None,:]).expand(*x.shape[:-1],4,4).flatten(-2)


def pilot_profile(v):
    # An alignment test using opposing triples, with cross-group
    # agreement providing an observable reliability estimate.
    u=remove(v[...,::2].mean(-1))
    w=remove(v[...,1::2].mean(-1))
    signal=(u*w).mean(-1,True)
    mean=(u+w)/2.
    power=mean.square().mean(-1,True)
    return mean,signal,power


def effect(z,t,y,g,info):
    table0=[]
    for j,k in enumerate(NAMES):
        for kind in SETTINGS:
            v=contrast(z,arrays(g,j,kind),t)
            p,h,b=pilot_profile(v)
            x=extend(p,j)
            forward=[]
            for r in REG:forward.append(r*x)
            forward.append((h/b.clamp_min(1.e-42)).clamp(0,1)*x)
            pred=torch.stack(forward)
            values=metrics(pred,y.expand_as(pred))
            raw=torch.stack((h.squeeze(-1).sum(-1),b.squeeze(-1).sum(-1),
                             drop(y,j).square().mean(-1).sum(-1)),-1)
            for method,r in zip([*map(str,REG),"TwoSides"],values.cpu().numpy()):
                for site,((num,den,w,d,u,a),f)in enumerate(zip(r,raw.cpu().numpy())):
                    table0.append(dict(info,gap=g,direction=k,setting=kind,shrinkage=method,
                       hole=site,loss=num,base=den,update=w,inner=d,estimate2=u,energy=a,
                       shared=f[0],projected=f[1],residual=f[2]))
    return table0


@torch.no_grad()
def run(home,i,job):
    configure()
    src,z=samples(home,i)
    book,_,_=s.packs(home,src,KEYS[src])
    name=next(iter(book.values()))["name"]
    rows=[]
    for stride in (1,4 if src=="Guided"else 16):
        x=z[:,::stride]
        t=torch.arange(28,x.size(1),8,device=z.device)
        y=remove((gather(x,[(0,0)],t)-gather(x,[(0,0)],t-1))[0])
        for g in m.GAPS:
            desc=dict(record=name,quarter=i%4,stride=stride,windows=len(t))
            rows.extend(effect(x,t,y,g,desc))
            print("complete",src,i,stride,g,flush=True)
    table(home/job/(str(i)+".csv"),rows)
    print("end",i,flush=True)


def collect(home,job):
    from collections import defaultdict
    groups=defaultdict(list)
    dims="record stride gap direction setting shrinkage".split()
    data=[v for i in range(8)for v in read(home/job/(str(i)+".csv"))]
    for v in data:groups[tuple(v[k]for k in dims)].append(v)
    out=[]
    assert len(groups)==2*2*2*2*5*6
    for label,rows in sorted(groups.items()):
        assert len(rows)==36
        def total(key):return sum(float(r[key])for r in rows)
        d=total("estimate2")
        summary=dict(zip(dims,label))
        summary.update(center=total("loss")/total("base"),survival=total("residual")/total("energy"),
             cosine=total("inner")/(d*total("energy"))**.5 if d>0 else "",
             agreement=total("shared")/total("projected"),holes_better=sum(float(r["loss"])<float(r["base"])for r in rows))
        out.append(summary)
        if label[1:3]==("1","14")and label[5]=="0.5":
            print(label[0],*label[3:5],*[round(summary[k],6)for k in ("center","cosine","agreement","survival")],flush=True)
    folder=home/job/"tables"
    table(folder/"axis.csv",out)
    table(folder/"sites.csv",data)
    archive(home,folder,["axis.csv","sites.csv"],"axis73_")


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    if i=="collect":collect(Path(path),job)
    else:run(Path(path),int(i),job)
