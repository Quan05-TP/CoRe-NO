"""Development on the spent archive, including fixed-boundary controls.

Real evaluation rows of the new archives are unavailable here. This file
tests the benefit of the external likelihood versus using the identical
oscillator library for interpolation and a discrete parameter estimate.
"""
from pathlib import Path
import sys
import csv
import time
import numpy as np
from observatory.h22 import bank as B
from . import resonance as R, legacy, mixture as M


def auc(y,q):
    from scipy.stats import rankdata
    n = y.sum()
    m = len(y)-n
    return (rankdata(q)[y].sum()-n*(n+1)/2)/max(n*m,1)


def evaluate(y,p,risk):
    t = B.rms(y)
    e = B.rms(p-y)
    q = B.status(y,p)
    q["relative"] = np.mean(e/t.clip(1.e-12))
    q["AUC"] = auc(t>e,risk)
    order = np.argsort(risk)
    n = len(order)//4
    for name,i in (("bottom",order[:n]),("top",order[-n:])):
        q[name] = 100*(1.-e[i].mean()/t[i].mean())
    return {k:round(float(v),7) for k,v in q.items()}


def candidates(x,grid,speeds,damping=25.,jitter=.0001,boundary=2):
    """Bayesian mixture, local matching, stacked conditioning, kernel profile."""
    z = np.asarray(x,dtype="f8")
    all_laws = M.grid_models(grid,speeds,damping,jitter,boundary)
    rows = []
    within = []
    coef = []
    penalty = []
    best_ll = []
    joint = np.zeros((91,91))
    for c,mu,a,r,f,s in all_laws:
        cov = np.linalg.inv(a)
        cov = cov.T@cov
        joint[:75,:75] += cov
        cross = cov@f
        joint[:75,75:] += cross
        joint[75:,75:] += f.T@cross+s
        scale = ((z@a)**2).mean(axis=1).clip(1.e-14)
        rows.append(z@f)
        within.append(scale*np.trace(s))
        best_ll.append(-.5*(r+75*np.log(scale)))
        prec = a@a.T
        var = np.diag(prec)
        penalty.append(.5*np.log(var).sum()-37.5*np.log(((z@prec)**2/var).mean(1).clip(1.e-14)))
        coef.append(-.5*(r+75*scale))
    joint[75:,:75] = joint[:75,75:].T
    result = np.stack(rows,1)
    norm = lambda a:(a*a).sum(1)
    a,r,f,s = M.conditional(joint/len(speeds),jitter=0)
    y = z@f
    ratio = norm(y)/(norm(y)+np.trace(s)*norm(z@a)/75.).clip(1.e-14)
    yield "Integrated",y,ratio,None
    within = np.stack(within,1)
    raw = np.stack(best_ll,1)
    for name,v,heat in (("LOO",np.stack(penalty,1),1.),("ScaleFixed",np.stack(coef,1),1.),
                        ("Uniform",raw*0.,1.),("MAP",raw,1.e-5),("Mix",raw,1.),
                        ("Diffuse",raw,4.)):
        pred,p,_,_ = M.average(result,v,within,r=heat)
        yield name,pred,p,(raw,within,result)


def run(work,out,step=3.):
    x,d = legacy.history(work)
    target = d[:,-1,3:7,3:7].reshape(len(x),16)
    speeds = np.arange(97.,562.,step)
    stats = []
    for mode in B.MODES:
        tic = time.perf_counter()
        z = x[:,B.geometry(mode)[1]]
        for b in (2,1,0):
            for name,y,q,_ in candidates(z,R.plan(mode),speeds,boundary=b):
                r = evaluate(target,y,q)
                stats.append(dict(mode=mode,edge=b,method=name,**r))
                print(mode,b,name, round(r["gain"],3), round(r["AUC"],3),
                      round(time.perf_counter()-tic,2),flush=True)
    with out.open("x",newline="",encoding="utf8") as f:
        a = csv.DictWriter(f,fieldnames=stats[0])
        a.writeheader()
        a.writerows(stats)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
