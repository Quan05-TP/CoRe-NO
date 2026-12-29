"""Post-score analysis on released panels. Never import the fresh archives."""
from pathlib import Path
import sys,csv
import torch
import numpy as np
from reach53.budget import configure
from .registry import ar,table,TICKS,NAMES,STEMS,sealed,valid,thefile
from .forecast import get
from .companion import sealed as second,predictions
from .prospect import manifest,EQUATIONS
from .verify60 import KEY
from .verify61 import SEAL
from .report import aggregate,read

METHODS=("Gradient","NoReject","NoAtom","MeanShell","OneSweep","SelfScale","Resolve","NoAnchor",
         "NoRay","NoGenerator","PointMass","AKR","Trace","RawPlane")
SLOTS=range(8)


def center(x):return x-x.mean(-1,True)


def norm(x):return torch.linalg.vector_norm(x,dim=-1)*.25


def field(x,y):
    # Orthogonal decomposition before taking square roots, sample by sample.
    # Oracle terms are unattainable diagnostics. Exact zeros stay zero.
    y=center(y)
    x=center(x)
    signal=norm(y)
    scale=signal.sum()
    error=norm(y-x)
    length=norm(x)
    dot=(y*x).mean(-1)
    along=dot/length.clamp_min(1.e-50)
    cos=along/signal.clamp_min(1.e-50)
    axis=(signal.square()-along.square()).clamp_min(0.).sqrt()
    ray=(signal.square()-along.relu().square()).clamp_min(0.).sqrt()
    assert torch.all(error>=ray-1.e-6*signal)
    low,high=torch.zeros_like(scale),torch.full_like(scale,10.)
    for _ in range(32):
        mid=.5*(low+high)
        e=length*mid-along
        up=((length*e/(axis.square()+e.square()).sqrt().clamp_min(1.e-50)).sum()>0.)
        high=torch.where(up,mid,high)
        low=torch.where(up,low,mid)
    def z(t):return (t.sum()/scale).item()
    return dict(loss=z(error),direction=z(ray),step=z(error-ray),reversal=z(ray-axis),
           calibrated=z(norm(y-x*mid)),coefficient=mid.item(),norm=z(length),
           mean_cos=z(signal*cos),inactive=z(signal*(length<1.e-7*signal)),
           negative=z(length*(cos<0)),bad=z((error-signal).relu()),
           good=z((signal-error).relu()),aligned=z(signal*(dot>0)))


@torch.no_grad()
def run(home,folder,slot):
    configure()
    a,_=sealed(home,KEY)
    b,_=second(home,SEAL)
    da=valid(home,a["split"])
    db=manifest(home)
    def tt(x):return torch.as_tensor(x,dtype=torch.double,device="cuda")
    rows=[]
    for tick in TICKS:
        for p in (*STEMS,*EQUATIONS[1:],"Maxwell"):
            if p in da:
                y=ar.load(thefile(home/"answer60a",p),da[p]["answer"])["y"]
                idx=da[p]["gaps"].index(8 if p=="Maxwell"else 14)
                series={n:get(home,a,slot,tick,n,p)["pred"][idx] for n in METHODS}
            else:
                y=ar.load(thefile(home/"answer61a",p),db[p]["answer"])["y"]
                series=predictions(home,slot,tick,p,b)[0]
            target=tt(y)
            for n in METHODS+(("Boundary","NoCheck","Strict","Assign")if p in db else ()):
                all_x=tt(series[n])
                for k in (0,3,5):
                    row=dict(tick=tick,slot=slot,method=n,panel=p,plan=NAMES[k])
                    rows.append(dict(**row,**field(all_x[:,k],target)))
            print("complete",slot,tick,p,flush=True)
    table(folder/f"lane{slot}.csv",rows)
    print("end",slot,flush=True)


def join(root):
    rows=[r for i in SLOTS for r in read(root/f"lane{i}.csv")]
    data=list(aggregate(rows,("tick","method","panel","plan")))
    assert all(r["entries"]==8 for r in data)
    path=root/"breakdown.csv"
    table(path,data)
    print("table",ar.stamp(path),len(data))
    for row in data:
        if row["tick"]=="time"and row["plan"]=="Back" and row["method"]in (
                "Gradient","OneSweep","NoAnchor","NoAtom","Boundary") and row["panel"]!="Maxwell":
            print(row["panel"],row["method"],*[round(row[k],4)for k in (
                "loss","direction","calibrated","coefficient","mean_cos","inactive","bad")])


if __name__=="__main__":
    dest,s,home=sys.argv[1:]
    if s=="join":join(Path(dest))
    else:run(Path(home),Path(dest),int(s))
