"""Training and tests on the historical arrays, no curator imports."""
import sys,time,json
from pathlib import Path
import numpy as np
from . import laws,belief
from .stream import history,fit_data,N,PLANS,GRID
R=("Wave-Layer","Wave-Gauss","pressure","maze","ocean","heating")

def prepare(folder,out):
    data=fit_data(folder)
    print("training rows",[len(w)for w in data],flush=True)
    for key in ("source","pooled","learned"):
        start=time.monotonic()
        c,p=laws.train(data,key)
        print(key,p.round(3),time.monotonic()-start,flush=True)
        np.savez(out/(key+".npz"),cov=c,pi=p)
    np.savez(out/"historical.npz",**history(folder))

def load(folder,name):
    with np.load(folder/(name+".npz"))as d:
        return d["cov"],d["pi"]

def trial(out,name,rules,temp=1.,ridge=0.,n=None):
    data=np.load(out/"historical.npz")
    x=np.vstack([data[k][:n,:N]for k in R])
    y=np.vstack([data[k][:n,N:]for k in R])
    sizes=np.cumsum([0]+[len(data[k][:n])for k in R])
    err=lambda y:np.sqrt((y*y).mean(1))
    score=lambda y:[np.mean(y[i:j])for i,j in zip(sizes,sizes[1:])]
    baseline=np.asarray(score(err(y)))
    c,p=load(out,name)
    c[:,1:N,1:N]+=ridge*(np.eye(N-1)+1)
    for rule in rules:
        start=time.monotonic()
        z=belief.evaluate((c,p),x,rule,temp)
        e=np.asarray(score(err(z["mean"]-y)))
        print(json.dumps(dict(rows=len(x),name=name,rule=rule,temp=temp,ridge=ridge,
                seconds=round(time.monotonic()-start,2),gain=(100*(1-e/baseline)).round(3).tolist(),
                pilot=(100*(1-np.array(score(err(z["initial"]-y)))/baseline)).round(2).tolist(),
                modes=np.array(score(1/np.square(z["post"]).sum(1))).round(2).tolist(),
                long=np.array(score((z["order"]<75).sum(1))).round(1).tolist())),flush=True)
if __name__=="__main__":
    folder=Path(sys.argv[1])
    if sys.argv[2]=="prepare":prepare(Path(sys.argv[3]),folder)
    else:trial(folder,sys.argv[2],sys.argv[6:],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5])or None)


def grid(out):
    for name in ("source","learned","pooled"):
        for t in ((1.,3.,9.)if name!="pooled"else (1.,)):
            for ridge in (0.,.003,.03):
                trial(out,name,PLANS,t,ridge,None)
