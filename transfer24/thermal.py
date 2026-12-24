"""Multiscale laws estimated from increments, conditional on measured motion.

One basis function is a finite difference on the observation graph,
oriented in either time, horizontal position, or depth. Learn a kernel
on these functions by estimating conditional response moments.
"""
from functools import lru_cache
import numpy as np
from . import sets as S
B = S.B


@lru_cache(None)
def incidence(mode):
    g = B.geometry(mode)[0]
    edges = []
    lags = []
    coords = []
    for i in range(len(g)):
        for j in range(i):
            d = g[i]-g[j]
            if np.count_nonzero(d)!=1:
                continue
            axis = int(np.flatnonzero(d)[0])
            if abs(d[axis])>(5 if axis==2 else 3):
                continue
            early,late = (i,j) if d[axis]<0 else (j,i)
            edges.append((early,late))
            lags.append(axis)
            coords.append((g[i]+g[j])*.5)
    path = np.eye(len(g))[np.asarray(edges)]
    return path[:,1]-path[:,0],np.array(lags),np.array(coords)


def amplitude(z):
    return np.sqrt(np.mean(z*z,axis=1,keepdims=True)).clip(1.e-8)


def robust(x):
    c = x-np.mean(x,axis=1,keepdims=True)
    s = amplitude(c)
    return c/s,s


def levels(x,mode):
    a,axis,center = incidence(mode)
    z,s = robust(x)
    out = [z]
    p = z@a.T
    for i in range(3):
        u = p[:,axis==i]
        out.append(u)
    return out,s


def planes(x,mode,kind):
    if x.shape[1]!=75:
        raise ValueError("observations")
    terms,s = levels(x,mode)
    z = terms[0]
    speed = amplitude(terms[-1])
    def balance(u):
        return u/(amplitude(u)+.16)
    v = [balance(p) for p in terms]
    if kind=="raw":
        return x,np.ones_like(s)
    if kind=="contrast":
        return z,s
    if kind=="scaled":
        return np.column_stack(terms),s
    if kind=="balanced":
        return np.column_stack(v),s
    phase = [u/np.sqrt(u.shape[1]) for u in v]
    t,x1,x2,q = phase
    corr = [np.log(speed+.008),np.log(amplitude(terms[1])+.008),
            np.log(amplitude(terms[2])+.008)]
    detail = np.column_stack([.8*t,.52*x1,.66*x2,.9*q])
    stats = np.column_stack(corr)
    if kind=="motion":
        return detail,s
    if kind=="scale":
        return np.column_stack([detail,.14*stats]),s
    if kind=="joint":
        return np.column_stack([detail,.12*stats]),(.42*s+.58*s*np.sqrt(speed))
    if kind=="time":
        return np.column_stack([.5*t,q,.08*stats]),s
    raise ValueError(kind)


@lru_cache(None)
def views(mode):
    """Exact horizontal and vertical reflections on the common measured subset."""
    g = B.geometry(mode)[0]
    index = {tuple(v):i for i,v in enumerate(g)}
    q = np.indices((4,4)).reshape(2,-1).T
    transform = []
    for a,b in ((0,0),(1,0),(0,1),(1,1)):
        h = g.copy()
        u = q.copy()
        if a:
            h[:,0] = 19-h[:,0]
            u[:,0] = 3-u[:,0]
        if b:
            h[:,1] = 19-h[:,1]
            u[:,1] = 3-u[:,1]
        order = [index.get(tuple(v),-1) for v in h]
        transform.append((np.array(order),u[:,0]*4+u[:,1],-1 if b else 1))
    return transform


def normalized(x,mode,kind):
    a,s = planes(x.astype('f8'),mode,kind)
    return a.astype('f4'),s.astype('f4')


def top(z,q,k=128,bs=64):
    dist = (z*z).sum(1)
    ranges,ind = [],[]
    for i in range(0,len(q),bs):
        a = q[i:i+bs]
        b = (a*a).sum(1,keepdims=True)+dist-2.*(a@z.T)
        r = np.argpartition(b,k-1,axis=1)[:,:k]
        near = np.take_along_axis(b,r,axis=1)
        u = np.argsort(near,axis=1)
        ranges.append(np.take_along_axis(near,u,axis=1))
        ind.append(np.take_along_axis(r,u,axis=1))
    return np.concatenate(ranges).clip(1.e-8),np.concatenate(ind)


def kernel(x,u,y,mode,kind,fold):
    w,keep = [],[]
    for i,j,b in (views(mode) if fold else views(mode)[:1]):
        mask = i>=0
        # For the three corners missing at the oldest lag, use the
        # most recent historical observation on exactly that receiver.
        g = B.geometry(mode)[0]
        if np.any(~mask):
            for h in np.where(~mask)[0]:
                where = np.flatnonzero(np.all(g[:,:2]==g[h,:2],axis=1)&(g[:,2]>g[h,2]))
                o = where[np.argsort(g[where,2])]
                if not np.any(mask[o]):
                    raise ValueError("unobserved site")
                near = o[mask[o]][0]
                i = i.copy()
                i[h] = i[near]
        xv = x[:,i]
        x1 = xv if b==1 else 1.-xv
        w.append(x1)
        keep.append(b*y[:,j])
    z,s = normalized(np.concatenate(w),mode,kind)
    q,t = normalized(u,mode,kind)
    labels = np.concatenate(keep)/s
    d,idx = top(z,q,k=128)
    candidates = labels[idx]
    def predict(n,r):
        a = d[:,:n]
        p = np.exp(-r*(a/a[:,0:1]-1.))
        p = p/p.sum(1,keepdims=True)
        return (p[:,:,None]*candidates[:,:n]).sum(1)*t
    return predict


def probes(root,mode):
    train = B.select(S.new(root,"plate"),mode)
    val = B.select(S.new(root,"plate","dev"),mode)
    z,y = train[:,:75],train[:,75:]
    q,v = val[:,:75],val[:,75:]
    for kind in ("contrast","scaled","balanced","motion","scale","time","joint"):
        for fold in (False,True):
            fn = kernel(z,q,y,mode,kind,fold)
            a = []
            for n in (8,32,128):
                for r in (1.,6.,18.):
                    out = fn(n,r)
                    d = B.status(v,out)
                    a.append(round(d["gain"],3))
            print(mode,kind,fold,a,flush=True)


if __name__=="__main__":
    from pathlib import Path
    import sys
    for mode in sys.argv[2:]:
        probes(Path(sys.argv[1]),mode)
