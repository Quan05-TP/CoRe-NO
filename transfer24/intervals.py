"""Post hoc paired bootstrap for the fixed simulation check."""
from pathlib import Path
import csv,sys
import numpy as np
from . import validation as V, directions as D, arrival as A
B = V.B
ARMS = ("Fixed80",*V.ARMS)


def risks(root,mode):
    h,y,_ = D.example(root,mode,"fit",2304)
    tr = A.fold(h,mode)
    del h
    f,z,_ = D.example(root,mode,"check",256)
    te = A.fold(f,mode,tr[2])
    a,b = D.baseline(f)
    cases = [(.8*a+.2*b).sum(1)]
    for arm in V.ARMS:
        mu,p = A.model(tr,arm)
        t = D.optimize(mu,p,y,V.RIDGE)
        del p
        c,v = A.model(te,arm)
        cases.append(c+v@t)
    return np.column_stack([B.rms(z-x)for x in cases]+[B.rms(z)])


def intervals(root,mode,log,iterations=10000):
    rng = np.random.default_rng(4629117)
    errors = risks(root,mode)
    for name,which in (("both",slice(None)),("stripes",slice(0,None,2)),("lens",slice(1,None,2))):
        y = errors[which]
        point = y.mean(0)
        # Replay the exact float32 Hold reduction used by B.status.
        point[-1] = np.ascontiguousarray(y[:,-1],dtype='f4').mean()
        for j,key in enumerate(ARMS):
            if abs(float(log[mode,name,key])-100.*(1.-point[j]/point[-1]))>5.2e-6:
                raise ValueError(("replication",mode,name,key,log[mode,name,key],100.*(1.-point[j]/point[-1])))
        def gap(z):
            foe = z[...,:-2]
            opponent = np.concatenate([foe,foe.min(-1,keepdims=True)],axis=-1)
            return (opponent-z[...,-2:-1])/z[...,-1:]*100.
        groups = [y[::2],y[1::2]] if name=="both" else [y]
        draws = []
        for i in range(0,iterations,100):
            idx = [g[rng.integers(len(g),size=(100,len(g)))].mean(1)for g in groups]
            draws.append(gap(np.mean(idx,axis=0)))
        l,r = np.quantile(np.concatenate(draws)[:iterations],[.025,.975],axis=0)
        for j,k in enumerate((*ARMS[:-1],"reselect")):
            yield dict(layout=mode,family=name,reference=k,delta=round(gap(point)[j],5),
                       lo=round(l[j],5),hi=round(r[j],5))


if __name__=="__main__":
    home = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    with Path(__file__).with_name("checked.csv").open() as f:
        log = {(r["layout"],r["family"],r["method"]):r["gain"] for r in csv.DictReader(f)}
    with dest.open("x",encoding="utf8",newline="") as f:
        w = None
        for mode in B.MODES:
            for r in intervals(home,mode,log):
                if w is None:
                    w = csv.DictWriter(f,r,lineterminator="\n")
                    w.writeheader()
                w.writerow(r)
                if r["family"]=="both":
                    print(mode,r["reference"],r["delta"],r["lo"],r["hi"],flush=True)
