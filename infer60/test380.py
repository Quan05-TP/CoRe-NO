"""Evaluate the frozen calibration without fitting any source or coefficient to validation."""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from . import learn364 as a
from . import sound363 as w
from .project349 import View,prox
from .linear348 import expand,reduce,resize,load,warm,right,spec
from .mesh303 import tick
from .registry import ar,save,table
from .report69 import archive
from . import morph379 as continue371
ROOT="test380a"
LOCK="a4880be39f5fe7480b7f1420eb83c71604a23b324da3e3bad53996a38c099992"
RATES=(.1,.03,.01,.003,.001,.0003,.0001,.00003,.00001)
def speed(home,i):
    p=home/continue371.ROOT/"sealed.json"
    assert ar.stamp(p)==LOCK
    r=ar.get(p)["items"][i]
    f=p.parent/r["path"]
    assert ar.stamp(f)==r["sha"]and (r["m"],r["method"])==continue371.JOBS[i]
    with np.load(f,allow_pickle=False)as g:c=torch.from_numpy(g["c"]).cuda()
    return c,r
def operator(wave,c):
    eye=torch.eye(4096,device="cuda")
    alpha=w.coefficient(c)
    B=torch.cat([wave.forward(x,alpha)[0]for x in eye.split(128)])
    assert B.isfinite().all()and B.shape==(4096,16384)
    return B.double()
def metrics(p,y):
    den=y.norm(dim=1)
    er=(p-y).norm(dim=1)
    return dict(mean=float((er/den).mean()),ratio=float(er.sum()/den.sum()),
                cosine=float(F.cosine_similarity(p,y,dim=1).mean()))
def evaluate(root,home,i):
    t=warm()
    wave=w.Wave()
    speed_map,rec=speed(home,i)
    m,method=rec["m"],rec["method"]
    fits=[(speed_map,method)]
    tests=[];rows=[]
    for c,k in fits:
        t0=tick()
        B=operator(wave,c)
        l,Q=spec(B@B.T)
        setup=tick()-t0
        h=save(root/f"matrix{m}_{k}.npz",data=B.cpu().numpy().astype(np.float32))
        # Validation images are opened for diagnostics only after the forward map has been fixed.
        x=load(home,m,"dev","x")
        y=load(home,m,"dev","y")
        z=reduce(y.double(),resize())
        oracle=z@B
        exact=wave.forward(z[:48].float(),w.coefficient(c))[0]
        check=float((oracle[:48]-exact).norm()/oracle[:48].norm())
        assert check<3.e-5
        item=dict(m=m,method=k)
        tests.append(dict(**item,**metrics(oracle,x),seconds=setup,check=check,sha=h))
        for r in RATES:
            model=View((B,Q,l),r)
            u=model.measure(x)
            lift=model.back(u,False).clamp(0.,1.)
            solutions=[(0,lift),*prox(model,u,True,.001,(16,64))]
            for n,p in solutions:
                v=metrics(p,y)
                forward=metrics(reduce(p.double(),resize())@B,x)
                err=p-y
                dn=y.norm(dim=1)
                rows.append(dict(**item,**v,damping=r,iterations=n,replay=forward["mean"],
                      deep=float((err[:,8192:].norm(dim=1)/dn).mean()),
                      shallow=float((err[:,:8192].norm(dim=1)/dn).mean())))
        focus=next(v for v in rows if v["method"]==k and v["damping"]==.01 and v["iterations"]==64)
        print("map",i,k,m,round(tests[-1]["mean"],5),round(focus["mean"],5),round(tick()-t,1),flush=True)
    ar.put(root/f"test{i}.json",dict(slot=i,records=tests,curves=rows))
    print("end",i,round(tick()-t,1),flush=True)
def summary(root,home):
    runs=[ar.get(root/f"test{i}.json")for i in range(8)]
    curves=[v for run in runs for v in run["curves"]]
    records=[v for run in runs for v in run["records"]]
    assert len(records)==8 and len(curves)==8*len(RATES)*3
    for v in records:
        assert ar.stamp(root/f"matrix{v['m']}_{v['method']}.npz")==v["sha"]
        sub=[r for r in curves if (r["m"],r["method"])==(v["m"],v["method"])]
        k=next(r for r in sub if r["damping"]==.01 and r["iterations"]==64)
        win=min(sub,key=lambda t:t["mean"])
        print(v["m"],v["method"],round(v["mean"],5),round(k["mean"],5),round(win["mean"],5),win["damping"],win["iterations"])
    table(root/"forward.csv",records)
    table(root/"curves.csv",curves)
    ar.put(root/"sealed.json",dict(source=LOCK,forward=ar.stamp(root/"forward.csv"),scores=ar.stamp(root/"curves.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["forward.csv","curves.csv","sealed.json"],"pack380_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:evaluate(root,home,int(job))
