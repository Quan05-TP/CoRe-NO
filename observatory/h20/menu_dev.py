"""Development evaluation with archived results from pilots.py."""
from pathlib import Path
import sys,time,json
import numpy as np
from . import utility as U,packets as P,stream as S,pilots,actions

def load(out,records):
    d={}
    for part in ("design","cal","historical"):
        data,sizes=pilots.arrays(out,part)
        x=data[:,:S.N]
        values=[]
        for path in records:
            with np.load(path.with_suffix(".npz"))as f:
                if part=="historical":
                    y=data[:,S.N:]
                    c=U.rms(f[part]-y[:,None])
                else:c=U.advantages(data,f[part])
            values.append(c)
        v=np.asarray(values).mean(0)
        if part=="historical":d["panel"]=x,v,np.cumsum(np.r_[0,sizes]),U.rms(y)
        else:d[part]=x,v,U.weights(sizes)
    return d

def gains(panel,i):
    x,v,grp,ref=panel
    err=v[np.arange(len(x)),i]
    return [round(100*(1-float(err[a:b].mean()/ref[a:b].mean())),4)for a,b in zip(grp,grp[1:])]

def review(folder,entries,variants):
    data=load(folder,entries)
    p=data["panel"]
    x=p[0]
    print(json.dumps(dict(n=len(entries),names=[k.stem for k in entries],
          fixed=[gains(p,i)for i in range(P.K**2)])),flush=True)
    for src,view,reg,hidden in variants:
        bank=actions.bank(folder,src,.03)if src!="none"else None
        t=time.perf_counter()
        q=U.Value(bank,reg,hidden,view).fit(data["design"],data["cal"])
        dur=time.perf_counter()-t
        for rule in ("adapt","open","binary","static","greedy"):
            q.rule=rule
            z=P.deploy(x,q)
            w=z["arm"]
            print(json.dumps(dict(src=src,view=view,reg=reg,hidden=hidden,policy=rule,
              elapsed=round(dur,3),count=np.bincount(w,minlength=64).tolist(),gain=gains(p,w))),flush=True)

def variants(quick=False):
    for src,view in [("none","speed"),("none","stats"),("learned","all"),("source","posterior")]:
        for reg,hidden in ([(.25,0),(1.,64)]if quick else
                        [(.02,0),(.25,0),(2.,0),(.3,128),(3.,128)]):
            yield src,view,reg,hidden
if __name__=="__main__":
    folder=Path(sys.argv[1])
    entries=sorted((folder/"menu").glob(sys.argv[2].rstrip("*")+"*.json"))
    review(folder,entries,variants(len(sys.argv)>3))
