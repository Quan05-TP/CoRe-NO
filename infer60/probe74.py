"""Exploratory H74 on instruments already scored in H73. No new foil access."""
import sys
from pathlib import Path
from collections import defaultdict
import torch,numpy as np
from reach53.budget import configure
from . import physics74 as p,layout74 as l,book70 as b
from .inspect73 import samples,KEYS
from .registry import ar,table
from .report import read
from .report69 import archive


def report(z,g,anchor,ctx):
    d=l.read(z,g)
    v=torch.cat((d["pilot"][:,:,None].expand(-1,-1,3,-1),d["extra"]),-1)
    rank,meta=p.choices(d["history"],g,anchor)
    y=p.ctr(d["answer"])
    def stack(j):
        trial=p.proposals(meta,j,v[:,:,j],g,anchor)[0]
        return p.rms(y[:,:,None]-trial).sum(1)
    result=torch.stack([stack(j)for j in range(3)],1)
    total=p.rms(y).sum(-1)
    assert (total>0).all()
    out=[]
    for mode in range(3):
        for i in range(9):
            signal=rank[i,mode-1].tolist()if mode else [0.,0.,0.]
            out.append(dict(ctx,hole=i,gap=g,price=len(l.past(g)[0]),layout=l.LAYOUTS[mode],
                agreement=signal[0],fraction=signal[1],evidence=signal[2],regression=float(meta[i,mode,-3]),
                ratio=float(meta[i,mode,-2]),residual=float(meta[i,mode,-1]),
                hist_shared=float(meta[i,mode,5]),hist_loss=float(meta[i,mode,2]),base=float(total[i]),
                **dict(zip(p.MODES,result[i,mode].tolist()))))
    return out


@torch.no_grad()
def run(home,i,job):
    configure()
    src,z=samples(home,i)
    rows=[]
    for tick in ("fixed","time"):
        anchor=b.replay.old_model(home,i,"SelfScale",tick,"cuda")
        for stride in (1,4 if src=="Guided"else 16):
            for g in l.GAPS:
                ctx=dict(clock=tick,record=src,stride=stride,quarter=i%4)
                rows+=report(z[:,::stride],g,anchor,ctx)
                print("complete",src,i,tick,stride,g,flush=True)
    table(home/job/(str(i)+".csv"),rows)
    print("end",i,flush=True)


def collect(home,job):
    data=[r for i in range(8)for r in read(home/job/(str(i)+".csv"))]
    fields="clock record stride gap layout".split()
    groups=defaultdict(list)
    for r in data:groups[tuple(r[k]for k in fields)].append(r)
    out=[]
    for key,v in sorted(groups.items()):
        assert len(v)==36
        get=lambda name:sum(float(r[name])for r in v)
        q=dict(zip(fields,key))
        q.update({k:get(k)/get("base")for k in p.MODES})
        q.update({k:get(k)/36 for k in "agreement fraction evidence regression ratio residual".split()})
        q["wins"]=sum(float(r["Shared"])<float(r["base"])for r in v)
        if q["clock"]=="fixed"and q["gap"]=="14"and q["stride"]=="1":
            print(*key,*[round(q[k],5)for k in ("H53","AKR","Quarter","OnePair","Regression","Aligned","Shared","Replace","agreement","evidence","wins")],flush=True)
        out.append(q)
    folder=home/job/"tables"
    table(folder/"probe.csv",out)
    table(folder/"blocks.csv",data)
    archive(home,folder,["probe.csv","blocks.csv"],"probe74_")


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    if i=="collect":collect(Path(path),job)
    else:run(Path(path),int(i),job)
