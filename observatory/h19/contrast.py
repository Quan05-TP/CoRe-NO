"""Training and historical development only. Compare observable stage and motion."""
import sys,json
import numpy as np
import torch
from pathlib import Path
from . import geometry,archive,local,stock,plates
from ..h15.source import norm,rms
from ..h15 import reader,orbit


def stats(x,y,plan):
    D=orbit.rates(plan)
    x,y=x.double(),y.double()
    z,s=norm(x)
    pace=rms(z@D.double())
    q=rms(y)/s
    def quant(v):return np.quantile(v.numpy(),[.1,.5,.9]).tolist()
    def corr(a,b):
        return float(np.corrcoef(a.log().reshape(-1),b.log().reshape(-1))[0,1])
    return dict(pace=quant(pace),spread=quant(s),relative=quant(q),
                motion=quant(rms(y)),front=quant(rms(x[:,:8]-x[:,8:16])),
                rows=len(q),association=corr(pace,q))


def exposure(h16):
    # Only the 40 public training cases 0:40 used in development.
    files=[h16/f"cache/train/therm{i:02d}.npz"for i in range(8)]
    x,t=[np.concatenate([np.load(p)[k]for p in files])for k in ("x","t")]
    par=np.array([d["p"]for i in range(8)for d in
                  json.loads((h16/f"index/train/dedalus{i}.json").read_bytes())])
    _,b,c,d=par.T
    grid=(np.arange(20)+.5)*4/20
    ref=d[:,None]*np.exp(-.5*((grid-b[:,None])/c[:,None])**2)
    def corr(i):
        a=x[:,i,:,0]
        return float(np.corrcoef(ref.ravel(),a.ravel())[0,1])
    return dict(quantiles=[0,.1,.5,.9,1.],
        intervals=np.quantile(np.diff(t[:,-13:]),[0,.1,.5,.9,1.]).tolist(),
        wall=[dict(median_time=float(np.median(t[:,i])),r=corr(i))for i in range(t.shape[1])])

def compare(root,h16):
    out={"observed_wall":exposure(h16)}
    for name in geometry.PLANS:
        p=reader.geometry(name)
        train=local.mini(root,name,"cpu")["fit"]
        dev=archive.load(root,name,"cpu")
        trace={k:stats(x,y,p) for k,(x,y)in [*zip(stock.ALL,train),*dev.items()]}
        forced=[]
        for i in (0,4):
            for j in range(5):
                fn=root/"cpu_trial"/"rolls"/f"s{i:02d}.{j:04d}.npz"
                with np.load(fn) as z:
                    if str(z["schema"])!="forced":raise ValueError("wrong condition")
                    n,s,_,half,warm,gap=plates.settings(i,j)
                    t=warm+12.*gap/s
                    desc=stats(torch.tensor(z[name]),torch.tensor(z["y"]),p)
                    forced.append(dict(batch=fn.name,earlier_time=t,later_time=t+gap/s,**desc))
        out[name]=dict(comparison=trace,forced=forced)
    return out

if __name__=="__main__":
    dest=Path(sys.argv[3])
    d=compare(Path(sys.argv[1]),Path(sys.argv[2]))
    dest.write_bytes((json.dumps(d,indent=2,allow_nan=False)+"\n").encode())
