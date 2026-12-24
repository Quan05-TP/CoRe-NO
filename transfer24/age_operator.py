"""Fit a common operator, its signed response, and its width derivative.

The local output q is jointly multiplied by one vector. The exterior
coordinates z get a different vector for each target. Coupling those
two by a Schur solve avoids ever forming a huge block sparse matrix.
"""
from pathlib import Path
import numpy as np
import time,sys
from . import age_gain as F
A,B,L=F.A,F.B,F.L


def views(a):
    _,d = F.even_odd(a)
    return a,d,d[::2]-d[1::2]


def arrays(q,z,y):
    q = np.ascontiguousarray(q)
    x = q.reshape(-1,q.shape[-1])
    w = max(np.sum(y*y),1.e-25)
    return (x.T@x/w,x.T@y.ravel()/w,z.T@z/w,z.T@y/w,
            (z.T@q.reshape(len(q),-1)/w).reshape(z.shape[1],16,-1))


def moments(q,z,y):
    return [arrays(*v)for v in zip(views(q),views(z),views(y))]


def fit(m,reg=.03,space=.08,weights=(.4,1.,.1)):
    if len(m)!=len(weights):
        raise ValueError("weight count")
    a,b,c,d,e=[sum(t*v for t,v in zip(weights,row))for row in zip(*m)]
    def prior(a,r):
        return a+r*np.diag(np.diag(a).clip(1.e-5))
    a = prior(a,reg)
    # Dampen unsupported slopes with a common penalty in the original
    # physical units. Without this term an unobserved derivative can
    # receive an arbitrarily large multiplier.
    c = c+np.eye(len(c))*space*max(np.trace(c)/len(c),1.e-6)
    h = e.reshape(len(c),-1)
    g = np.linalg.solve(c,np.column_stack([d,h]))
    p = g[:,:16]
    u = g[:,16:].reshape(-1,len(b))
    j = h.reshape(-1,len(b)).T
    coef = np.linalg.solve(a-j@u,b-j@p.ravel())
    return coef,p-(u@coef).reshape(-1,16)


def evaluate(q,z,model):
    c,w = model
    return q@c+z@w


def trace(x,d,mode,kind):
    x = x.astype(float)-.5
    pts = np.array(B.geometry(mode)[0])
    if kind=="Direct":
        return x
    if kind=="Off":
        return np.zeros((len(x),1))
    if kind=="Head":
        return np.column_stack([x,d.mean(1)])
    parts=[]
    for ij in np.unique(pts[:,:2],axis=0):
        ix = np.flatnonzero((ij==pts[:,:2]).all(1))
        v = x[:,ix[np.argsort(pts[ix,2])]]
        parts.extend([v[:,:1],np.diff(v,axis=1)])
    t = np.column_stack(parts)
    if kind=="Jump":
        return t
    if kind=="Spread":
        return np.column_stack([t,d.mean(1),d[:,F.FRONT],d[:,F.BALANCED]])
    if kind=="Scale":
        p = np.maximum(x.std(1),.01)
        return np.column_stack([t,t*(np.log(p)+2.6)[:,None]])
    raise ValueError(kind)


def build(x,d,mode,arm,kind,stats=None):
    if arm=="None":
        q,s = np.zeros((len(x),16,1)),None
    elif arm=="Mean":
        q,s = d.mean(1)[...,None],None
    else:
        q,s = F.design(x,d,mode,arm,stats)
    z = trace(x,d,mode,kind)
    return q,z,s


def screen(root,mode,seed,budget):
    x,d,y = F.portion(root,"learn",mode,seed,budget)
    v,p,u = F.portion(root,"screen",mode,seed,budget)
    def show(name,t):
        print(mode,seed,budget,name,*np.round(F.scores(u,t),4),flush=True)
    show("Mean",p.mean(1))
    for arm in ("None","Mean","Stack","Static","Motion"):
        for kind in ("Direct","Jump","Scale","Head","Spread","Off"):
            if kind=="Off" and arm=="None":
                continue
            q,z,s = build(x,d,mode,arm,kind)
            m = moments(q,z,y)
            a,b,_ = build(v,p,mode,arm,kind,s)
            for i,w in enumerate(((.4,1.,.15),(.05,1.,.15),(1.,0.,0.),(1.,1.,.25))):
                for j,r in enumerate((.002,.02,.2,2.)):
                    model = fit(m,.024,r,w)
                    show(f"{arm}-{kind}-{i}{j}",evaluate(a,b,model))
            del q,z,m,a,b


if __name__=="__main__":
    for mode in B.MODES:
        screen(Path(sys.argv[1]),mode,int(sys.argv[2]),sys.argv[3])
