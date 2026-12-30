"""Secondary, descriptive comparison across initial spectral scales."""
from pathlib import Path
import sys,torch,numpy as np
from . import score79 as s,stats79 as st
from .registry import table,TICKS,SLOTS
from .report69 import archive
from .report import read
from .inspect77 import center,norm
from reach53.budget import configure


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
        idx=torch.arange(len(y),device="cuda")
        j=torch.arange(y.size(1),device="cuda")
        for tick in TICKS:
            act=gpu(s.tr.archive(home,i,tick,label,order)["action"]).long()
            pkg=s.tr.archive(home,i,tick,label,pred)
            a=act[...,0]
            f=gpu(pkg["field"])
            r=norm(center(f-y[:,:,None,None,:]))
            z=center(f[idx[:,None],j,a])
            v=center(y)
            conf=gpu(pkg["signal"])[idx[:,None],j,a,0]
            for b in (-1,0,1,2):
                mask=((idx%18)//6==b) if b>=0 else idx>=0
                size=unit[mask].sum()
                err=r[idx[:,None],j,a][mask]
                losses=err.sum((0,1))/size
                e=r[mask,:,:,0]
                w=conf[mask]
                select=w.argsort(-1)[:,4:]
                row=dict(slot=i,record=p,clock=tick,gap=g,width=b,n=int(mask.sum()),
                    mass=float(size/unit.sum()),best_layout=float(e.sum((0,1)).min()/size),
                    query_oracle=float(e.min(-1).values.sum()/size),
                    overall=float(losses.min()),uniform=float(e.mean(-1).sum()/size),
                    half=float(err[...,0].gather(1,select).sum()/unit[mask].gather(1,select).sum()))
                for name in (*s.c.NEW,"H53","AKR","Trace","Hard77","Mix77","Impulse","NoOperator"):
                    k=s.c.READERS.index(name)
                    row[name]=float(losses[k])
                    u=z[mask,:,k]
                    q=v[mask]
                    row["cos"+name]=float((q*u).sum()/(q.norm()*u.norm()).clamp_min(1.e-35))
                out.append(row)
            print("complete",p,g,tick,flush=True)
    table(dest/f"unit{i}.csv",out)
    print("end",i,flush=True)


def collect(home,dest,key):
    s.card(home,"field",key)
    files=[f"unit{i}.csv"for i in SLOTS]
    data=[r for f in files for r in read(dest/f)]
    keys="record gap clock width".split()
    out=[]
    for row in sorted(set(tuple(r[k]for k in keys)for r in data)):
        sub=[r for r in data if tuple(r[k]for k in keys)==row]
        assert len({r["slot"]for r in sub})==len(sub)==8
        a=dict(zip(keys,row))
        a.update({k:np.mean([float(r[k])for r in sub])for k in sub[0]if k not in (*keys,"slot")})
        out.append(a)
        if row[1:3]==("14","fixed"):
            print(row[0],row[-1],*[round(a[k],6)for k in
                  ("mass","Oriented","Round79","Single79","Mix77","Impulse","H53","AKR",
                   "best_layout","query_oracle","half","cosOriented","cosMix77")])
    table(dest/"summary.csv",out)
    archive(home,dest,files+["summary.csv"],"strata79_")


if __name__=="__main__":
    job,slot,path,key=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(job),key)
    else:run(Path(path),int(slot),Path(job),key)
