"""Propagate observed defects into the action space of a fitted model.

For candidate j let q_j be the increments on its strip and e_j its exterior
residual. A time translation and a gain error give two distinct tangent
directions on each measured face. Project exterior errors onto those
directions. Transfer each estimated discrepancy through the corresponding
local tangent, a spatially averaged tangent or the tangent of an opposite
face. Pool using the exterior weights. All coefficients mapping those
directions to the response are shared across latent trajectories.
"""
from functools import lru_cache
import numpy as np
from . import directions as D, harmonic as H
B = D.B


@lru_cache(None)
def ports(mode):
    g = B.geometry(mode)[0]
    ind = {tuple(x):j for j,x in enumerate(g)}
    a,b,c = [],[],[]
    # Two vertical and two lateral faces. Retain only exact time pairs.
    for j,(x,z,t) in enumerate(g):
        if t or (x,z,-1) not in ind:
            continue
        code = 0 if z<=4 else 1 if z>=15 else 2 if x<=4 else 3
        a.append(j)
        b.append(ind[(x,z,-1)])
        c.append(code)
    x,z = np.indices((4,4)).reshape(2,16)
    r = np.array([3.5-z,.5+z,3.5-x,.5+x])/4.
    # Smooth weights and binary counterpart for the nearer face.
    return np.array(a),np.array(b),np.array(c),r


def gradients(trajectories):
    # Tangent field at the final response time and a symmetric
    # low-frequency proxy. Past synthetic predictions, not new readings.
    v = trajectories.reshape(*trajectories.shape[:-1],4,4,10)
    final = v[...,-1,:,:]
    u = final[...,3:7]
    d = v[...,-2,:,:]
    a = u-d[...,3:7]
    temporal = .5*(u-v[...,-3,:,3:7])
    vertical = .5*(final[...,4:8]-final[...,2:6])
    horiz = np.gradient(u,axis=-2)
    laplace = np.diff(final[...,2:8],2,axis=-1)
    second = u-2*d[...,3:7]+v[...,-3,:,3:7]
    return np.stack([u,a,temporal,vertical,horiz,laplace,second],-1).reshape(*u.shape[:-2],16,7)


def face(x,q,mode,source="fit"):
    i,j,c,m = ports(mode)
    def channels(v):return .5*(v[...,i]+v[...,j]),v[...,i]-v[...,j]
    x0,dx = channels(x[:,None,:])
    q0,dq = channels(q)
    if source=="measured":
        amp,vel = x0,dx
    else:
        amp,vel = q0,dq
    mu = .5*(q0+x0)
    u = np.stack([amp,vel],-1)
    err = x0-q0
    # Use the same physical scale for all four faces including those
    # with vanishing instantaneous temporal derivatives.
    scale = np.mean(x*x,axis=-1).clip(1.e-12)
    outputs = []
    for k in range(4):
        w = c==k
        if not np.any(w):
            raise ValueError("empty face")
        g = u[:,:,w]
        a = np.swapaxes(g,-1,-2)
        r = a@g+np.eye(2)*(.25*w.sum()*scale)[:,None,None,None]
        p = np.linalg.solve(r,a@err[:,:,w,None])[...,0]
        e = dx[:,:,w]-dq[:,:,w]
        # Include an orthogonal mismatch channel and gradient residual.
        t = ((g[...,1]*e).mean(-1)/(.2*scale[:,None]+(g[...,1]**2).mean(-1)))
        z = (np.mean(err[:,:,w]**2,-1)/scale[:,None])**.5
        outputs.append(np.concatenate([p,t[:,:,None],z[:,:,None]],-1))
    return np.stack(outputs,-2).clip(-3.,3.)


def push(x,p,h,mode,arm="Full",source="fit"):
    # Conditional tangent, shape [sample, action, parameter].
    w = h["weight"]
    vel = gradients(h["full"])
    r = face(x,p["traces"],mode,source)
    if arm=="Reverse":
        r = r[:,:,::-1]
    if arm=="Scramble":
        # Permute orientation of the two pairs without touching weights.
        r = r[:,:,[2,3,0,1]]
    _,_,_,m = ports(mode)
    transfer = np.stack([.5*np.ones_like(m),m-.5])
    profiles = []
    f = np.einsum("nkfd,lfp->nklpd",r,transfer)
    # The common trace and residual alongside their projections
    # separate ordinary amplitude errors from lag errors.
    if arm=="OnlyDelay":
        vel = vel[...,[1,2]]
        f = f[...,1:2]
    if arm=="OnlyScale":
        vel = vel[...,:1]
        f = f[...,:1]
    profiles.append(np.einsum("nk,nklpd,nkpe->nplde",w,f,vel,optimize=True))
    # Keep information about the two propagation axes distinct.
    for axes in ([0,1],[2,3]):
        h0 = np.einsum("nkfd,lfp->nklpd",r[:,:,axes],transfer[:,axes])
        if arm=="OnlyDelay":
            h0 = h0[...,1:2]
        if arm=="OnlyScale":
            h0 = h0[...,:1]
        profiles.append(np.einsum("nk,nklpd,nkpe->nplde",w,h0,vel,optimize=True))
    if arm=="Velocity":
        return np.einsum("nk,nkpd->npd",w,vel)
    acc = [v.reshape(len(x),16,-1)for v in profiles[1:]]
    if arm not in ("OnlyDelay","OnlyScale"):
        acc.append(np.einsum("nk,nkpd->npd",w,vel)[...,1:])
    return np.concatenate(acc,-1)


def tensors(root,mode,fold,n):
    from . import paths as P
    x,y,idx = P.sample(root,mode,fold,n)
    r = P.read(root/"paths"/mode/fold,x)
    h = H.describe(x,r,mode)
    return h,y[:,H.A.CORE],x,r


def features(data,mode,arms,stats=None,base="NoTransit"):
    h,y,x,p = data
    a,d,s = D.design(h,mode,base,stats)
    v = [d]
    for arm in arms:
        if arm=="Measured":
            v.append(push(x,p,h,mode,"Full","measured"))
        else:
            v.append(push(x,p,h,mode,arm))
    return a,np.concatenate(v,-1),s


def trial(root,mode,limit,regs=(.001,.003,.01),relative=.5):
    fit = tensors(root,mode,"fit",limit)
    dev = tensors(root,mode,"dev",384)
    def row(k,reg,z):
        y = dev[1]
        q = [B.status(y[a::2],z[a::2])["gain"] for a in (0,1)]
        print(mode,k,reg,*np.round([B.status(y,z)["gain"],*q],3),flush=True)
    for arm in ("Plain","Velocity","OnlyDelay","OnlyScale","Full","Scramble","Reverse","Measured"):
        parts = [] if arm=="Plain" else [arm]
        a,d,s = features(fit,mode,parts)
        b,v,_ = features(dev,mode,parts,s)
        for reg in regs:
            t = D.optimize(a,d,fit[1],ridge=reg,relative=relative)
            row(arm,reg,b+v@t)


if __name__=="__main__":
    import sys
    from pathlib import Path
    for mode in B.MODES:
        trial(Path(sys.argv[1]),mode,int(sys.argv[2]))
