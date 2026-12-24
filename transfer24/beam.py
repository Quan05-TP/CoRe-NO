"""Search for alternate excitation explanations at competing wave speeds.

Resolved propagation demands the right support as well as a good local
linearization. Rather than using the top of the speed likelihood once,
keep several separated hypotheses for both clock and excitation, and
choose by measured residual.
"""
from pathlib import Path
from functools import lru_cache
import time,sys
import numpy as np
from . import chart as C, repair as Z
E,R,B = C.E,C.R,C.B


def distinct(score,atom,k,exclusion=3.):
    ids = []
    v = score.copy()
    for _ in range(k):
        i = np.argmax(v,1)
        ids.append(i)
        d = ((atom[i,None,:2]-atom[None,:,:2])**2).sum(2)
        v[d<exclusion**2] = -np.inf
    return np.stack(ids,axis=1)


def initialize(x,v,atom,width=4,ridge=.003):
    """A small beam of support sets. Entries have nominal unit height."""
    a = v.T@v/len(v)
    factor = np.linalg.inv(np.linalg.cholesky(a+np.eye(len(a))*ridge*np.trace(a)/len(a))).T
    q,f = x@factor,v@factor
    norms = (f*f).sum(1).clip(1.e-16)
    sizes = (q*q).sum(1).clip(1.e-16)
    raw = (x*x).sum(1).clip(1.e-16)
    n = len(q)
    y = q[:,None,:]
    paths = np.empty((n,1,0),int)
    for j in range(3):
        dot = y@f.T
        strength = .84*(2.*dot-norms)+.16*dot.clip(0.)**2/norms
        i = distinct(strength.reshape(-1,len(f)),atom,width).reshape(n,-1,width)
        ids = np.concatenate([np.repeat(paths[:,:,None,:],width,2),i[...,None]],axis=3).reshape(n,-1,j+1)
        err = q[:,None] - f[ids].sum(2)
        alt = x[:,None] - v[ids].sum(2)
        cost = .75*(err*err).sum(2)/sizes[:,None]+.25*(alt*alt).sum(2)/raw[:,None]
        # Prefer sets with distinct pulse centers over width-only
        # variations. Remove permutation copies within this search.
        if j:
            for m,r in enumerate(ids):
                unique = set()
                for b in np.argsort(cost[m],kind="stable"):
                    key = tuple(sorted(r[b]))
                    if key in unique:
                        cost[m,b] = np.inf
                    unique.add(key)
        keep = np.argsort(cost,axis=1,kind="stable")[:,:width]
        h = np.arange(n)[:,None],keep
        paths = ids[h]
        if j:
            yield atom[paths],cost[h]
        y = err[h]


def subgrid(x,mode,speeds,prior,width=3,n=26,widths=(1.9,2.85,4.2,5.9)):
    grid = R.plan(mode)[:75]
    atom = E.dictionary(n,widths)
    rows = []
    for i,c in enumerate(speeds):
        g = R.kernels(c,25.,grid)
        samples = E.sample(g,n,widths)
        for q,cost in initialize(x[None],samples,atom,width):
            for locations,value in zip(q[0],cost[0]):
                rows.append((value+float(prior[i]),c,locations))
    return sorted(rows,key=lambda r:r[0])


def split(x,mode,best,levels=14,limit=4,starts=18):
    # Multiple likelihood peaks can be displaced by dispersion. Add the
    # best nonlinear speed to the search even if absent from that list.
    a,r,f,u = C.factors(mode)
    scores = -.5*(r+75*np.log(((x@a)**2).mean(1).clip(1.e-14)))
    idx = C.C.peaks(scores[None],levels,avoid=2)[0]
    speeds = np.r_[best[12],C.SPEEDS[idx]]
    gaps = np.r_[0.,(scores.max()-scores[idx]).clip(0.,120.)]*.0025
    h = subgrid(x,mode,speeds,gaps,width=limit)
    proposals = []
    for k in (2,3):
        good = [v for v in h if len(v[2])==k]
        include = []
        count = {}
        for _,speed,l in good:
            if count.get(speed,0)>=2:
                continue
            count[speed] = count.get(speed,0)+1
            include.append((speed,l))
            if len(include)>=starts:
                break
        proposals.append(include)
    return proposals


def rerun(x,mode,best,levels=14,limit=4,starts=14,repair=True):
    x = np.ascontiguousarray(x,dtype=float)
    proposals = split(x,mode,best,levels=levels,limit=limit,starts=starts)
    candidates = [best]
    for group in proposals:
        for j in range(0,len(group),6):
            c,u = zip(*group[j:j+6])
            source = np.stack(u)
            k = source.shape[1]
            a = np.broadcast_to(x,(len(c),75))
            y,w,e,g = E.joint(a,source,np.asarray(c),mode,steps=21,fit_drag=True)
            p = np.zeros((len(c),11))
            p[:,:3*k] = w[:,:3*k]
            p[:,-2:] = w[:,-2:]
            scores = e/max(x@x,1.e-14)
            candidates.extend(np.column_stack([scores,g,np.full(len(c),k),p,y[:,75:]]))
    pool = np.stack(candidates)
    order = pool[:,0].argsort(kind="stable")
    out = pool[order[0]]
    if repair and out[0]>1.e-7:
        take = pool[order[:4]]
        v = np.broadcast_to(x,(len(take),75))
        for step,unseen in ((1.65,False),(1.8,True)):
            take,p = Z.repair(v,take,mode,steps=21,step=step,unseen=unseen)
            pool = np.row_stack([pool,p[:,1:]])
            out = pool[pool[:,0].argmin()]
            if out[0]<1.e-7:
                break
    return out,pool


def old(work,root,mode):
    from . import legacy
    x,y = legacy.history(work)
    z = y[:,-1,3:7,3:7].reshape(-1,16)
    with np.load(root/f"repair_{mode}_1.npz",allow_pickle=False)as r:
        a = r["rows"].copy()
    p = x[:,B.geometry(mode)[1]].astype(float)
    gain = B.status(z,a[:,14:])["gain"]
    tic = time.process_time()
    for i in np.flatnonzero(a[:,0]>1.e-7):
        new,lab = rerun(p[i],mode,a[i])
        print(mode,i,len(lab),round(a[i,0],6),"%6.1e"%new[0],
              round(time.process_time()-tic,2),flush=True)
        a[i] = new
    print("all",mode,gain,B.status(z,a[:,14:])["gain"],(a[:,0]<1.e-7).sum(),flush=True)
    np.savez(root/f"beam_{mode}.npz",rows=a)


if __name__=="__main__":
    old(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
