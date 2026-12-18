"""One common unbiased linear predictor for both future frames and all 44 laws."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from evolve import panel
from latent import bank
from .operator import join, split
from .replay import PANELS, hashfile, dump, paired, labels, mse


def matrices():
    xy = np.argwhere(panel.MASK)
    patch = np.indices((10,10)).reshape(2,-1).T+5
    obs = np.column_stack((np.tile(xy,(5,1)),np.repeat(np.arange(-4,1),15)))
    dst = np.column_stack((np.tile(patch,(2,1)),np.repeat([1,2],100)))
    delta = obs[:,None]-np.vstack((obs,dst))
    pairs, ids = np.unique(delta.reshape(-1,3), axis=0, return_inverse=True)
    items = []
    for v, nugget, _ in bank._laws(pairs.T.astype(float)):
        a = v[ids].reshape(75,275)
        k = a[:,:75]+nugget*np.eye(75)
        c1, c2 = np.split(a[:,75:],2,1)
        lag = v[(pairs == [0,0,1]).all(1)].item()
        items.append((k,.5*(c1+c2),c2-c1,.5*(1+nugget+lag),2*(1+nugget-lag)))
    return tuple(np.stack(x) for x in zip(*items))


def optimal(k,c,offset):
    sol = np.linalg.solve(k, np.column_stack((c,np.ones(len(k)))))
    z,u = sol[:,:-1], sol[:,-1]
    return z + np.outer(u/u.sum(),offset-z.sum(0))


def risks(data,mid,change):
    k,cm,cd,vm,vd = data
    def evaluate(a,c,v):
        return v+np.sum(a*(k@a-2*c),axis=(1,2))/a.shape[1]
    m = evaluate(mid,cm,vm)
    d = evaluate(change,cd,vd)
    return np.column_stack((m+.25*d,d))


def oracle(data):
    k,cm,cd,vm,vd = data
    a = np.stack([optimal(u,c,1) for u,c in zip(k,cm)])
    b = np.stack([optimal(u,c,0) for u,c in zip(k,cd)])
    m = vm+np.mean(np.sum(a*(k@a-2*cm),1),1)
    d = vd+np.mean(np.sum(b*(k@b-2*cd),1),1)
    return np.column_stack((m+.25*d,d))


def weighted(data, weights, ref):
    k,cm,cd,_,_ = data
    alpha, beta = (weights.reshape(-1,2)/ref).T
    def mix(w,a):
        return (w@a.reshape(len(w),-1)).reshape(a.shape[1:])
    def coeff(w,c,dc):
        w = w/w.sum() if w.sum()>0 else np.full(len(w),1/len(w))
        return optimal(mix(w,k),mix(w,c),dc)
    mid = coeff(alpha,cm,1.)
    change = coeff(.25*alpha+beta,cd,0.)
    return mid, change, risks(data,mid,change)/ref


def solve(data, tol=2e-6):
    ref = oracle(data)
    if ref.min()<=0:
        raise ValueError("nonpositive oracle risk")
    def objective(w):
        w = w.clip(min=0.)
        r = weighted(data, w, ref)[2].ravel()
        return -float(w@r), -r
    n = ref.size
    res = minimize(objective, np.full(n,1/n), jac=True, method="SLSQP",
                   bounds=[(1e-12,1.)]*n,
                   constraints=[dict(type="eq",fun=lambda w:w.sum()-1.,
                                     jac=lambda w:np.ones_like(w))],
                   options=dict(ftol=1e-13,maxiter=400))
    w = np.maximum(res.x,0.)
    w /= w.sum()
    mid, change, ratios = weighted(data,w,ref)
    # A purely increment-limited dual leaves the midpoint undetermined.
    # Resolve that face by optimizing the field subject to this fixed increment.
    if w[::2].sum() < 1.e-7:
        w[::2] = 0.
        w /= w.sum()
        _, change, _ = weighted(data,w,ref)
        k, cm = data[:2]
        def field(v):
            a = v/ref[:,0]
            a /= a.sum()
            mix = lambda x: (a @ x.reshape(len(a),-1)).reshape(x.shape[1:])
            m = optimal(mix(k),mix(cm),1.)
            return m, risks(data,m,change)/ref
        def subobjective(v):
            r = field(v)[1][:,0]
            return -float(v@r), -r
        face = minimize(subobjective,np.full(n//2,2/n),jac=True,method="SLSQP",
                        bounds=[(0.,1.)]*(n//2),
                        constraints=[dict(type="eq",fun=lambda v:v.sum()-1.,
                                          jac=lambda v:np.ones_like(v))],
                        options=dict(ftol=1.e-13,maxiter=350))
        mid, ratios = field(face.x)
    lo, hi = float(w@ratios.ravel()), float(ratios.max())
    if not np.isfinite([lo,hi]).all() or hi-lo>tol or lo<1-tol:
        raise ArithmeticError((res.message,lo,hi))
    info = dict(lower=lo,upper=hi,gap=hi-lo,active=int((w>1e-7).sum()),
                law_endpoint_weights=w.reshape(-1,2).tolist(),ratios=ratios.tolist(),
                oracle=ref.tolist(),columns=["field","change"])
    return mid, change, info


def evaluate(work, out):
    data = matrices()
    m,d,info = solve(data)
    print(info["lower"], info["upper"], info["gap"], flush=True)
    avg = weighted(data,np.full(len(data[0])*2,1/(2*len(data[0]))),oracle(data))[:2]
    rows = []
    for h,(pub,raw) in PANELS.items():
        for t in panel.TASKS:
            f = t+".test.npz"
            with np.load(work/pub/f) as z:
                obs = z["readings"].astype(float)
            x = obs.reshape(len(obs),-1)
            q = np.zeros((len(obs),5,20,20))
            q[:,:,panel.MASK] = obs
            estimates = dict(Linear=join(x@m,x@d), Average=join(x@avg[0],x@avg[1]),
                             Trace=bank.predict(q)[0],TraceOff=bank.predict(q,"no_trace")[0])
            raw_path = work/raw/f
            if hashfile(raw_path) != json.loads((Path("latent/results")/h/"seal.json").read_bytes())["sources"][f]:
                raise ValueError("changed test labels")
            with np.load(raw_path) as s:
                if not np.array_equal(s["x"][:,:,panel.MASK], obs):
                    raise ValueError("changed readings")
                target = s["y"].astype(float)
                groups = labels(t,s["group"].tolist())
            for metric,fn in (("field",lambda y:y),("change",lambda y:split(y)[1])):
                err = {a:np.sqrt(mse(fn(v)-fn(target))) for a,v in estimates.items()}
                for arm in ("Trace","TraceOff","Average"):
                    rows.append(dict(panel=h, task=t, metric=metric, rmse=err["Linear"].mean(),
                                     **paired(err,groups,"Linear",[arm])))
    dump(out/"linear.csv",rows)
    with (out/"linear.json").open("x") as f:
        json.dump(info,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    evaluate(a.work,a.out)
