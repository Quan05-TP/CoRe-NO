"""Risk comparisons of transport and residual directions.

All responses are fitted from simulations. Grouped update dictionaries
are always defined on the spatial response, never on a flattened
mixture of candidates and test cases.
"""
from pathlib import Path
import numpy as np
import sys,time
from . import response as R
from .response import H,D,I,A,B,G,P,CENTER
from . import relay as T

ARMS = ("Mean","Plain","Causal","All","Transfer","Flow","Reversed","Joined")
SIZES = dict(fit=2304,cal=384,dev=384,check=256)


def heatset(root,mode,fold,offsets):
    # Work by simulation split, with whole initial states held apart.
    x,y,z = I.sample(root/"training",fold,mode,256,offsets)
    return x,z.reshape(len(x),160),np.arange(len(x))


def data(root,mode,domain,fold,index=0,nets=None,offsets=None):
    if domain=="varying":
        x,r,z,ids = R.stored(root,mode,fold,SIZES[fold])
    elif domain=="heat":
        if nets is None:
            nets = T.network(root,mode,index)
        if offsets is None:
            offsets = (0,5,10,15) if fold=="fit" else (0,)
        # Fit the decision on out-of-fit cases from the cal split.
        # Never use scores from a test simulation to fit a reader.
        x,z,ids = heatset(root,mode,"cal" if fold=="fit" else fold,offsets)
        r = T.predict(nets,x)
    else:
        raise ValueError(domain)
    return x,r,z,ids


def prepare(mode,domain,x,r,stats=None):
    h,base,tr,z = R.library(x,r,mode,domain)
    folded = A.fold(h,mode,stats)
    p,q = R.transmission(z,tr,h,mode)
    w = h["weight"]
    y = h["full"]
    mu = (w[...,None]*y).sum(1)
    alt = np.stack(list(base.values()),-1)
    # Per-episode calibration covariates. No empirical distribution of
    # new observations is used. Later scaling uses simulated examples.
    power = H.magnitude(mu[...,CENTER])
    width = H.magnitude(y[...,CENTER]-mu[:,None,CENTER])
    spread = np.sqrt(((width**2)*w).sum(1))
    amp = H.magnitude(z-z.mean(1,keepdims=True)).clip(1.e-8)
    diff = (H.magnitude(z[:,None]-tr)*w).sum(1)
    e = h["evidence"]
    evidence = (e*w[...,None]).sum(1)
    rates = H.magnitude(alt.transpose(0,2,1))/amp[:,None]
    access = np.stack([power,spread,diff,H.magnitude(mu)],-1)/amp[:,None]
    scores = np.column_stack([np.log(.0005+np.column_stack([access,rates])),
                              np.log(.01+spread/power.clip(1.e-10)),evidence])
    central = mu[:,CENTER]
    texture = H.magnitude(central-central.mean(-1,keepdims=True))
    ctr = np.log((texture+1.e-8)/(power+1.e-8))
    u = np.column_stack([scores,ctr])
    return dict(base=base,alt=alt,fold=folded,phase=p,flow=q,features=u,profile=mu,
                spread=spread,width=width,defect=diff,signal=power)


def design(p,arm):
    a,v,s,(h,d,r) = p["fold"]
    if arm=="Mean":
        return a,p["alt"]
    if arm=="Plain":
        return a,v
    if arm=="Fixed":
        return a,np.empty((*a.shape,0))
    if arm in ("Causal","All","Relative","Smooth"):
        return A.model(p["fold"],arm)
    if arm=="Reversed":
        # Reflect the *correction only* across the propagation axis.
        u = np.concatenate([p["phase"],p["flow"]],-1)
        t = u.reshape(len(u),4,4,-1)[:,:,::-1,:].reshape(u.shape)
    elif arm=="Transfer":
        t = p["phase"]
    elif arm=="Flow":
        t = p["flow"]
    elif arm=="Joined":
        t = np.concatenate([p["phase"],p["flow"]],-1)
    else:
        raise ValueError(arm)
    # Spatial mean versus texture, with two distinct physical directions.
    m = t.mean(1,keepdims=True)
    u = t.reshape(len(t),4,4,-1)
    h1 = np.broadcast_to(u.mean(1,keepdims=True),u.shape).reshape(t.shape)
    h2 = np.broadcast_to(u.mean(2,keepdims=True),u.shape).reshape(t.shape)
    b,d = A.model(p["fold"],"All")
    return b,np.concatenate([d,t,h1,h2,np.broadcast_to(m,t.shape)],-1)


def fit(p,y,arm,ridge=1.e-4,idx=slice(None),relative=.5):
    a,v = design(p,arm)
    v1 = v[idx]
    return D.optimize(a[idx],v1,y[idx],ridge,relative=relative)


def predict(p,arm,theta):
    a,v = design(p,arm)
    return a+v@theta


def batch(root,mode,domain,fold,index=0,stats=None,offsets=None):
    x,r,v,ids = data(root,mode,domain,fold,index,offsets=offsets)
    p = prepare(mode,domain,x,r,stats)
    return p,v[:,CENTER].astype(float),ids


def report(root,mode,domain,index=0,arms=ARMS):
    train,y,_ = batch(root,mode,domain,"fit",index)
    dev,v,ids = batch(root,mode,domain,"dev",index,train["fold"][2])
    test,z,k = batch(root,mode,domain,"check",index,train["fold"][2])
    def summarize(tag,a,b):
        if domain=="varying":
            s = slice(None,None,2),slice(1,None,2)
        else:
            s = slice(256),slice(256,None)
        h = [B.status(v,a)["gain"],B.status(z,b)["gain"]]
        h += [B.status(z[j],b[j])["gain"]for j in s]
        print(mode,domain,tag,*np.round(h,4),flush=True)
    for name in dev["base"]:
        summarize(name,dev["base"][name],test["base"][name])
    for arm in arms:
        for reg in ([.0001,.0008] if domain=="heat" else [.0001]):
            t = fit(train,y,arm,reg)
            summarize(arm+"."+str(reg),predict(dev,arm,t),predict(test,arm,t))


if __name__=="__main__":
    for m in B.MODES:
        report(Path(sys.argv[1]),m,sys.argv[2],int(sys.argv[3]),sys.argv[4:] or ARMS)
