"""Post-score H78 selection audit with within-trajectory and within-stratum controls."""
from pathlib import Path
import sys,torch,numpy as np
from . import score78 as s
from .registry import table,TICKS,SLOTS
from .report69 import archive
from .report import read
from .inspect77 import center,norm
from reach53.budget import configure


def accept(score,units,half=True):
    m=score.flatten()
    idx=units.flatten()
    out=torch.ones_like(m)
    if half:
        out.zero_()
        for v in idx.unique():
            a=(idx==v).nonzero().flatten()
            assert len(a)%2==0
            out[a[m[a].argsort(stable=True)[len(a)//2:]]]=1.
        assert float(out.sum()*2)==len(m)
    return out.reshape(score.shape)


@torch.no_grad()
def run(home,i,dest,key):
    configure()
    book,order,pred=s.card(home,"field",key)
    out=[]
    def gpu(x):return torch.as_tensor(x,device="cuda")
    for p,d,g in s.db.plans("field"):
        label=s.db.label(p,d,g)
        y=gpu(s.db.data(home,"field",book,p,d,g,"answer"))
        unit=norm(center(y))
        n,t=unit.shape
        I,J=torch.arange(n,device="cuda")[:,None],torch.arange(t,device="cuda")[None,:]
        idx=I.expand(n,t)
        groups={"Global":idx*0,"Cell":(idx%18)//2,"Track":idx}
        for tick in TICKS:
            act=gpu(s.tr.archive(home,i,tick,label,order)["action"])[...,0].long()
            pkg=s.tr.archive(home,i,tick,label,pred)
            conf=gpu(pkg["signal"])[I,J,act,0]
            f=gpu(pkg["field"])[I,J,act]
            r=norm(center(f-y[...,None,:]))
            for kind in ("All",*groups):
                w=accept(conf,groups.get(kind,idx),kind!="All")
                tot=(w*unit).sum()
                for j in (-1,0,1,2):
                    m=w if j<0 else w*((idx%18)//6==j)
                    mass=(m*unit).sum()
                    if not m.any():continue
                    rec=dict(slot=i,record=p,gap=g,clock=tick,subset=kind,band=j,
                             count=int(m.sum()),mass=float(mass/unit.sum()),avg_prob=float((conf*m).sum()/m.sum()),
                             hit=float(((r[...,0]<unit)*m).sum()/m.sum()))
                    for name in ("Impulse","Hard77","Mix77","H53","AKR","Trace","NoOperator"):
                        val=r[...,s.c.READERS.index(name)]
                        rec[name]=float((m*val).sum()/mass)
                    out.append(rec)
            print("complete",p,g,tick,flush=True)
    table(dest/f"unit{i}.csv",out)
    print("end",i,flush=True)


def collect(home,dest,key):
    s.card(home,"field",key)
    files=[f"unit{i}.csv"for i in SLOTS]
    data=[r for f in files for r in read(dest/f)]
    keys="record gap clock subset band".split()
    out=[]
    for row in sorted(set(tuple(r[k]for k in keys)for r in data)):
        sub=[r for r in data if tuple(r[k]for k in keys)==row]
        assert len({r["slot"]for r in sub})==len(sub)
        a=dict(zip(keys,row),slots=len(sub))
        a.update({k:np.mean([float(r[k])for r in sub])for k in sub[0]if k not in (*keys,"slot")})
        out.append(a)
        if row[1:3]==("14","fixed")and(row[-1]=="-1"or row[3]=="Global"):
            print(row[0],row[3],row[4],*[round(a[k],6)for k in ("count","mass","avg_prob","hit","Impulse","Mix77","AKR")])
    table(dest/"summary.csv",out)
    archive(home,dest,files+["summary.csv"],"accept78_")


if __name__=="__main__":
    job,slot,path,key=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(job),key)
    else:run(Path(path),int(slot),Path(job),key)
