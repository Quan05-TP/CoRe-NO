"""SNIST development only. No access to test observations."""
from pathlib import Path
import sys,time,numpy as np,torch
from . import echo467 as v
from .registry import ar,table
from .report69 import archive
ROOT="screen468a"
SEED=64403
def screen(root,home,i,spec=v,it=1100):
    v.tick=time.perf_counter
    torch.set_num_threads(1)
    x,y=(torch.as_tensor(v.db.read(home,k))for k in list(v.db.CATALOG)[:2])
    keep=torch.arange(len(x))%6!=5
    x,y,val,z=x[keep],y[keep],x[~keep],y[~keep]
    rng=torch.Generator().manual_seed(130697)
    noise=torch.randn(val.shape,generator=rng)
    hold=torch.cat([val+x.std()*noise*j for j in (0,1,2)])
    k=spec.NAMES[i]
    model=spec.build(x,y,k,SEED)
    info=v.train(model,x,y,SEED,it,0.,batch=32)
    q=v.estimate(model,hold).view(3,100,9)
    err=(q-z).square()
    summary=dict(key=k,**info,overall=float(err.mean().sqrt()),deep=float(err[:,:,6:].mean().sqrt()),
          shallow=float(err[:,:,:3].mean().sqrt()),**{f"noise{j}":float(err[j].mean().sqrt())for j in (0,1,2)})
    ar.put(root/f"r{i}.json",summary)
    print("end",k,*[round(summary[l],2)for l in ("overall","deep","noise0","noise1","noise2","elapsed")],flush=True)
def summary(root,home,spec=v,number=468):
    rows=[ar.get(root/f"r{i}.json")for i in range(len(spec.NAMES))]
    assert [r["key"] for r in rows]==list(spec.NAMES)
    table(root/"screen.csv",rows)
    ar.put(root/"sealed.json",dict(seed=SEED,source=v.LOCK,rows=rows))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["screen.csv","sealed.json"],f"pack{number}_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:screen(root,home,int(job))
