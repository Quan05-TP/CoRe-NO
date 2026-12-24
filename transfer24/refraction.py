"""Combine fine wave propagation, source sensitivity and conditional risk."""
from pathlib import Path
import numpy as np
import time,sys
from . import refit as J, response as R, arrival as A
from . import mixture as M
B,D,H,C = R.B,R.D,R.H,R.CENTER
T = J.T


def select(o,w):
    a = np.arange(len(w["rank"]))[:,None]
    idx = w["rank"]
    f = o["fit"][a,idx].copy()
    old = f[:,:,3]+.0015*f[:,:,4]-.006*f[:,:,7]
    new = w["objective"][:,:,1,0]+.0015*w["objective"][:,:,1,1]-.006*f[:,:,7]
    vals = w["value"][:,:,1]
    f[:,:,3:5] = w["objective"][:,:,1]
    f[:,:,8:] = vals[:,:,75:]
    r = dict(o,fit=f,traces=vals[:,:,:75],rays=w["rays"][:,:,1])
    return r,old,new


def library(x,o,w,mode):
    r,old,new = select(o,w)
    h = H.describe(x,r,mode)
    z = w["value"][:,:,:,75:]
    coarse = w["origin"][:,:,75:]
    a = w["rays"][:,:,1]
    opt = a[...,C]
    if not np.allclose(opt,z[:,:,1],rtol=1.e-5,atol=1.e-7):
        raise ValueError("order")
    origin = w["path"]
    prior = H.describe(x,o,mode)
    mu = (prior["full"]*prior["weight"][...,None]).sum(1)
    base = (a*h["weight"][...,None]).sum(1)
    lin = prior["anchor"].sum(1)
    alt = dict(Linear=lin,Inverse=mu[:,C],Pair=coarse.mean(1),
               Replay=z[:,:,0].mean(1),Refit=opt.mean(1),
               First=opt[:,0],Weighted=base[:,C],Half=(lin+base[:,C])*.5)
    aidx = np.arange(len(x))
    alt["Best"] = opt[aidx,np.argmin(new,axis=1)]
    alt["MinError"] = opt[aidx,np.argmin(r["fit"][:,:,3],axis=1)]
    for d in (.008,.02,.08):
        u = M.responsibility(-new/d)
        alt["Kernel"+str(int(1000*d))] = (u[:,:,None]*opt).sum(1)
    # Do not condition on sample identity or archive prior mass.
    return dict(x=x.astype(float),kind=r["fit"][:,:,0],h=h,alt=alt,
                change=old-new,base=base,score=new,old=origin,
                coarse=mu,prop=w["rays"][:,:,0],w=w,r=r)


def actions(o):
    a = o["alt"]["Weighted"]
    b = np.stack(list(o["alt"].values()),-1)
    return a,b


def compress(v):
    # Orthogonal sum of constant, both axial variations and other modes.
    p = v.reshape(len(v),4,4,-1)
    m = p.mean((1,2),keepdims=True)
    g = p.mean(1,keepdims=True)-m
    f = p.mean(2,keepdims=True)-m
    return np.concatenate([np.broadcast_to(q,p.shape).reshape(v.shape)
                           for q in (m,g,f,p-f-g-m)],-1)


def measure(o,stats=None):
    h = o["h"]
    q = h["full"]
    wt = h["weight"]
    z = o["x"]
    t = o["w"]
    p = t["value"][:,:,:,75:]
    a = o["base"][:,C]
    src,signals = T.source_geometry(t,z)
    g = H.magnitude
    w = o["kind"]
    score = o["score"]
    s = np.sqrt((a*a).mean(1,keepdims=True)).clip(1.e-6)
    values = [np.log(.00001+np.abs(score)),score,o["change"],
              w,H.direction(p[:,:,0],p[:,:,1]),(g(p[:,:,0]-p[:,:,1])/s).clip(0.,5.),
              H.direction(q[...,C],a[:,None]),H.direction(q[...,C],o["coarse"][:,None,C]),
              H.direction(q,t["path"])]
    for j in range(signals.shape[-1]):
        values.append(signals[:,:,j])
    x = np.stack(values,-1)
    if stats is None:
        stats = (x.mean((0,1)),x.std((0,1)).clip(.025))
    scale = ((x-stats[0])/stats[1]).clip(-3.,3.)
    d = np.stack([u for u in src.values()],-1)
    u = t["value"][:,:,1,75:]
    j = wt[...,None,None]
    base = (d*j).sum(1)
    v = np.concatenate([base,((d-u[...,None])*j).sum(1)],-1)
    e = ((u[...,None]-a[:,None,:,None])*scale[:,:,None]*j).sum(1)
    f = a[:,:,None]*(wt[...,None]*scale).sum(1)[:,None,:]
    alt = np.concatenate([v,e,f],-1)
    return alt,stats


def collect(root,mode,fold,n=None):
    x,r,y,w,cost = J.read(root,mode,fold,n)
    return library(x,r,w,mode),y[:,C].astype(float),cost


def prepare(o,mode,stats=None):
    h = o["h"]
    broad = A.fold(h,mode,None if stats is None else stats[0])
    e,n = measure(o,None if stats is None else stats[1])
    a,b = actions(o)
    return dict(a=a,b=b,fold=broad,influence=e,stats=(broad[2],n))


def basis(u,arm):
    a,b = u["a"],u["b"]
    f = u["fold"]
    if arm=="Stack":
        return a,b
    if arm=="Partition":
        return a,compress(b)
    if arm=="Full":
        return a,A.grouped(b)
    if arm=="Tangent":
        return a,np.concatenate([b,u["influence"]],-1)
    if arm in ("Plain","Spatial","Causal","All"):
        return a,np.concatenate([b,A.model(f,arm)[1]],-1)
    if arm in ("Transport","Response"):
        tag = "All" if arm=="Transport" else "Causal"
        return a,np.concatenate([b,u["influence"],A.model(f,tag)[1]],-1)
    raise ValueError(arm)


def report(root,mode,n,methods):
    o,y,cost = collect(root,mode,"fit",n)
    d,z,co = collect(root,mode,"check")
    t = prepare(o,mode)
    v = prepare(d,mode,t["stats"])
    def score(name,b):
        s = [B.status(z[j],b[j])["gain"]for j in (slice(None),slice(0,None,2),slice(1,None,2))]
        print(mode,n,name,*np.round(s,4),flush=True)
    for name,b in d["alt"].items():
        score(name,b)
    for k in methods or ("Stack","Partition","Full","Plain","Tangent","Spatial","Causal",
                         "All","Response","Transport"):
        a,m = basis(t,k)
        b,p = basis(v,k)
        for reg in (.0001,.001,.01):
            from . import pathlaw as L
            r = L.weighted(a,m,y,reg,relative=.5)
            score(k+str(reg),b+p@r)


if __name__=="__main__":
    for m in B.MODES:
        report(Path(sys.argv[1]),m,int(sys.argv[2]),sys.argv[3:])
