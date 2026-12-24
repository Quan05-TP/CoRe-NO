"""Control audit on simulation starts withheld even from model screening.

The weights and ridge are fixed to the same values for both layouts.
The guard protects only low mode-wise skill on calibration
folds. It cannot ensure out-of-distribution recovery.
"""
from pathlib import Path
import numpy as np
import csv,time,sys
from . import harmonic as H,directions as D,arrival as A,historical as E

B = H.B
ARMS = ("Plain","Smooth","Causal","Relative","All")
RIDGE = 1.e-4


def compare(root,mode):
    def data(fold,n,stats=None):
        h,y,idx = D.example(root,mode,fold,n)
        q,r = D.baseline(h)
        v = h["field"]
        b = (.8*q+.2*r).sum(1)
        diff = ((v-q[:,None])**2*h["weight"][:,:,None,None]).sum((1,2,3))
        return A.fold(h,mode,stats),y,diff,b
    train,y,_,_ = data("fit",2304)
    cal,c,spread,ref = data("cal",384,train[2])
    test,z,v,f = data("check",256,train[2])
    print(mode,"ready",flush=True)
    def guard(u,p,tau=.1):
        # Signed advantage relative to zero in a given orthogonal group.
        # A positive contrast is necessary for selecting the extra group
        # on average under squared risk. No per-test adaptation.
        a,b = H.divide(u),H.divide(p)
        value = 2*(a*b).sum(-1)-(a*a).sum(-1)
        good = value.mean(0)>tau*value.std(0)/np.sqrt(len(value))
        return good
    cases = [("Fixed80",f,ref)]
    for arm in ARMS:
        mu,p = A.model(train,arm)
        theta = D.optimize(mu,p,y,RIDGE)
        del p
        def amap(packet):
            a,b = A.model(packet,arm)
            return a+b@theta
        cases.append((arm,amap(test),amap(cal)))
    rows = []
    for key,u,w in cases:
        good = guard(w,c)
        for name,sel in (("both",slice(None)),("stripes",slice(0,None,2)),("lens",slice(1,None,2))):
            g = B.status(z[sel],u[sel])
            status = B.status(z[sel],(H.divide(u)[:,good]).sum(1)[sel])
            score = ((u*u).sum(1)/(v+1.e-12))[sel]
            hit = B.rms(z[sel])>B.rms(z[sel]-u[sel])
            err = g["gain"]
            rows.append(dict(layout=mode,method=key,family=name,observations=len(hit),
                             gain=round(err,5),hit=round(float(hit.mean()),5),
                             AUC=round(E.auc(hit,score),5),kept=int(good.sum()),
                             guarded=round(status["gain"],5)))
            print(mode,key,name,round(err,3),round(E.auc(hit,score),3),good.sum(),flush=True)
    return rows


if __name__=="__main__":
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    if out.exists():
        raise FileExistsError(out)
    table = []
    for mode in B.MODES:
        table.extend(compare(root,mode))
    with out.open("x",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,table[0],lineterminator="\n")
        w.writeheader()
        w.writerows(table)
