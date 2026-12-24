"""Estimate the response of hidden paths to resolved innovations.

The measured residual X minus the mean of synthetic traces lives in
a 75-dimensional space. Deep profiles need not be in that space.
We estimate the map across those two spaces twice, from the fit split
and from the individual posterior proposals, then separate resolved
and unresolved responses before fitting a risk-weighted decision.
"""
from pathlib import Path
import numpy as np
from . import advance as W
R,H,A,B,I,D = W.R,W.H,W.A,W.B,W.I,W.D
CENTER = W.CENTER


def moments(h,tr,z):
    w = h["weight"]
    v = h["full"]
    t = (w[...,None]*tr).sum(1)
    a = (w[...,None]*v).sum(1)
    scale = z.std(1).clip(1.e-7)
    delta = z-t
    # Work in units of observed variability. The return to the original
    # units happens after multiplication by the conditional map.
    alpha = w[...,None]**.5
    u = (tr-t[:,None])*alpha/scale[:,None,None]
    k = (v-a[:,None])*alpha/scale[:,None,None]
    return dict(scale=scale,motion=delta/scale[:,None],visible=u,hidden=k,mean=a)


def learn(obs,y,idx=slice(None),ridge=.12):
    # Exterior errors are rarely centered and may contain source bias.
    # Carry an affine component with its own unpenalized intercept.
    x = obs["motion"][idx]
    z = (y[idx]-obs["mean"][idx])/obs["scale"][idx,None]
    center = x.mean(0)
    mean = z.mean(0)
    a = x-center
    g = a.T@a/len(x)
    g += np.eye(g.shape[0])*max(1.e-9,np.mean(np.diag(g))*ridge)
    p = np.linalg.inv(np.linalg.cholesky(g)).T
    y0 = (a@p).T@(z-mean)/len(x)
    return center,mean,p,y0


def solve(obs,system,local=3.,flip=False):
    mx,my,p,k = system
    u,f = obs["visible"],obs["hidden"]
    d = (obs["motion"]-mx)@p
    j = u@p
    r = f-j@k
    if flip:
        r = r[:,::-1]
    # Local solve in the span of hypotheses. W is the residual
    # covariance in proposal space for a linear Gaussian update.
    gram = j@j.swapaxes(-1,-2)
    n,b = gram.shape[:2]
    eye = np.eye(b)
    h = eye+local*gram
    w = np.linalg.solve(h,np.broadcast_to(eye,h.shape))
    c = np.sum(j*d[:,None],-1)
    a = local*(w@c[...,None]).squeeze(-1)
    eta = np.einsum("bi,bij->bj",a,r)
    # Distinguish the further contraction of uncertainty from a shift
    # in conditional mean. Both are in prior units until rescaled.
    visible = np.einsum("bi,bij->bj",a,j)
    power = (d*d).sum(1)
    paid = (d*visible).sum(1)
    residual = (power-paid)/d.shape[1]
    rank = (np.trace(eye-w,axis1=1,axis2=2))
    uncertainty = np.sum(r*(w@r),axis=1).clip(0.)
    removed = ((r*r).sum(1)-uncertainty).clip(0.)
    s = obs["scale"][:,None]
    return dict(global_update=(my+d@k)*s,local_update=eta*s,
                noise=uncertainty*s*s,contraction=removed*s*s,
                residual=residual,rank=rank,explained=paid/power.clip(1.e-12))


def modes(z):
    q = z.reshape(*z.shape[:-1],4,4,10)
    y = q[...,3:7].reshape(*q.shape[:-2],16)
    a,b,c,d = y.transpose(1,0,2)
    return np.stack([d,.5*(d-b),.5*(c-a),d-c],-1)


def trial_fields(obs,system,flip=False):
    ref = obs["mean"]
    fields,meta = [],[]
    for k,reg in enumerate((.04,1.,25.)):
        s = solve(obs,system,reg,flip=flip)
        scale = H.magnitude(ref[:,CENTER]).clip(1.e-9)
        noise = s["noise"][:,CENTER]
        identified = s["contraction"][:,CENTER]
        rel = np.sqrt(noise.mean(1))/scale
        rem = np.sqrt(identified.mean(1))/scale
        if not k:
            fields.append(modes(s["global_update"]))
        a = modes(s["local_update"])
        fields.append(a)
        meta.extend([np.log1p(s["residual"].clip(0.)),s["rank"],s["explained"],
                     np.log(.02+rel),np.log(.02+rem)])
        if k==1:
            q = (noise+identified+.01*scale[:,None]**2)
            support = identified/q
            signed = modes(ref)*support[...,None]
            fields.extend([a*support[...,None],signed])
            denom = noise+ref[:,CENTER]**2+.05*scale[:,None]**2
            shrink = noise/denom
            fields.append(modes(ref)*shrink[...,None])
    return np.concatenate(fields,-1),np.column_stack(meta)


def collect(root,mode,domain,fold,index=0,stats=None,offsets=None):
    x,r,z,ids = W.data(root,mode,domain,fold,index,offsets=offsets)
    h,base,tr,f = R.library(x,r,mode,domain)
    obs = moments(h,tr,f)
    del h,base,tr,f
    p = W.prepare(mode,domain,x,r,stats)
    return p,obs,z.astype(float),ids


def grouped(t):
    # Factorized two-scale correction. Separate the common mode, mean
    # along each axis, and the remainder. Keep a compact representation.
    v = t.reshape(len(t),4,4,-1)
    base = np.broadcast_to(v.mean((1,2),keepdims=True),v.shape)
    low = np.broadcast_to(v.mean(1,keepdims=True),v.shape)
    far = np.broadcast_to(v.mean(2,keepdims=True),v.shape)
    return np.concatenate([v,base,low,far],-1).reshape(len(t),16,-1)


def decision(p,arm,extra=None):
    a = p["fold"][0]
    v = p["alt"]
    if arm=="Pool":
        return a,v
    if arm=="Scale":
        return a,grouped(v)
    if arm=="Harmonic":
        return a,A.grouped(v)
    if arm=="Spatial":
        return a,np.concatenate([v,W.design(p,"Plain")[1]],-1)
    if arm=="Time":
        return a,np.concatenate([v,W.design(p,"Causal")[1]],-1)
    if arm=="Transit":
        return a,np.concatenate([v,W.design(p,"All")[1]],-1)
    if arm in ("Global","Secant","Negative","Local","Static","Resolved"):
        u = extra[0]
        if arm=="Global":
            u = u[...,:4]
        if arm=="Local":
            u = u[...,4:]
        if arm=="Static":
            u = u[...,::4]
        if arm=="Resolved":
            u = u[...,:16]
        return a,np.concatenate([v,W.design(p,"All")[1],grouped(u)],-1)
    raise ValueError(arm)


def compare(root,mode,domain,index=0,arms=None):
    import time
    if not arms:
        arms = ("Pool","Scale","Harmonic","Spatial","Time","Transit","Global","Static","Secant","Negative")
    train,o,y,_ = collect(root,mode,domain,"fit",index)
    test,r,z,_ = collect(root,mode,domain,"check",index,train["fold"][2])
    y = y.astype(float)
    g = learn(o,y)
    u,f = trial_fields(o,g)
    v,q = trial_fields(r,g)
    for arm in arms:
        t = time.process_time()
        a,b = decision(train,arm,trial_fields(o,g,True) if arm=="Negative" else (u,f))
        d,e = decision(test,arm,trial_fields(r,g,True) if arm=="Negative" else (v,q))
        vals = []
        for reg in ([.0001] if domain=="varying" else [.0001,.001]):
            th = D.optimize(a,b,y[:,CENTER],reg)
            j = d+e@th
            halves = (slice(0,None,2),slice(1,None,2)) if domain=="varying" else (slice(256),slice(256,None))
            vals += [B.status(z[k][:,CENTER],j[k])["gain"]for k in (slice(None),*halves)]
        print(mode,domain,arm,*np.round(vals,4),round(time.process_time()-t,3),flush=True)
        del b,e


if __name__=="__main__":
    import sys
    root = Path(sys.argv[1])
    for mode in B.MODES:
        compare(root,mode,sys.argv[2],int(sys.argv[3]),sys.argv[4:])
