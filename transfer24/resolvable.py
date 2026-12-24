"""Coordinate-free reachability of changes in a candidate response.

Each exterior fit produces two numerical resolutions and an independent
refit on the second grid. Measure how the shallow-to-deep complex gain
changes between them. Transport that change back to the prediction grid.
Separate directions in which refitting the hidden source or speed can
leave the exterior nearly unchanged. Only synthetic path evaluations and
the 75 ordinary inputs participate.
"""
from pathlib import Path
import time,sys
import numpy as np
from . import pathlaw as L, refraction as V, pairedpaths as Q
H,C,B,A = L.H,L.C,L.B,V.A


def adj(x):
    return x.swapaxes(-1,-2).conj()


def contraction(jac,b,rel=.022,noise=.01):
    # Each row corresponds to one free continuous coordinate. In prior
    # units P=(I + Jx Jx^T / sigma^2)^-1. Resolved variance and residual
    # variance add up to the original covariance on the response.
    j,k = jac[...,:75],jac[...,75:]
    scale = np.maximum(b*rel,1.e-8)
    g = j@adj(j)
    ix = np.arange(g.shape[-1])
    g[...,ix,ix] += scale[...,None]**2
    prior = adj(k)@k
    remain = (adj(k)@np.linalg.solve(g,k))*scale[...,None,None]**2
    reduction = prior-remain
    h = np.arange(16)
    c = prior.copy()
    c[...,h,h] += (noise*(np.trace(c,axis1=-1,axis2=-2)/16.+scale**2))[...,None]
    # Mode-by-mode retention in the smoothed prior geometry.
    u = np.linalg.cholesky(c)
    w = np.linalg.inv(u)
    power = w@reduction@adj(w)
    return reduction,remain,u,w,power


def visibility(x,fine,base):
    t = np.arange(fine["jac"].shape[2])
    source = t<3*fine["dims"][...,0,None]
    prior = np.where(source,np.where(t%3==2,.32,.78),.38)
    j = fine["jac"]*prior[...,None]
    s = np.linalg.norm(x,axis=1)[:,None]
    selected = []
    action,components = [],[]
    y = fine["value"][:,:,1,75:]
    refit = y-fine["value"][:,:,0,75:]
    z = y-base[:,None]
    for rel in (.006,.04):
        drop,left,l,w,g = contraction(j,s,rel=rel,noise=.045)
        signal = np.trace(drop+left,axis1=-2,axis2=-1).clip(1.e-18)
        d = np.stack([y,z,refit,y-fine["origin"][...,75:]],-1)
        h = w@d
        r = g@h
        out = l@r
        action.extend([out,l@(g@r)])
        # Ratio of resolved response variance along each proposed change.
        v = np.sum(h*r,axis=-2)/np.sum(h*h,axis=-2).clip(1.e-18)
        selected.extend([np.trace(g,axis1=-2,axis2=-1)/16.,
                         np.trace(drop,axis1=-2,axis2=-1)/signal])
        components.append(v)
        # Residual sensitivity along the proposed response. These
        # powers also expose motion from weakly identified hypotheses.
        d2 = np.sum(d*d,axis=-2).clip(1.e-18)
        rem = np.sum(d*(left@d),axis=-2)/d2
        relative = np.log1p(np.sqrt(np.maximum(rem,0.)/d2)).clip(0.,5.)
        components.append(relative)
    f = np.concatenate([np.stack(selected,-1),*components],-1)
    return np.concatenate(action,-1),f


def phasebank(e,f,w,reverse=False,same=False):
    # Compare two grids or two fits at *matched* positions and all
    # distances. The transported complex component is decomposed into
    # the projection on the original direction and its quadrature.
    src = H.harmonic(e)
    dst = H.harmonic(f)
    norm = H.magnitude
    power = (norm(src)**2+norm(dst)**2).mean(-1,keepdims=True)
    floor = np.sqrt(power)[...,None]*.09+1.e-12
    def unit(y):
        return y/(np.abs(y)+floor)
    a = unit(src)
    b = unit(dst)
    h = b*a.conj()
    if reverse:
        h = h[...,::-1]
    u = h[...,3:5,:]
    eh = src[...,3:5,:]
    dh = dst[...,3:5,:]
    proposals,meta = [],[]
    def add(c):
        c = (c*w[...,None,None]).sum(1)
        v = L.combine(c)*.5
        proposals.extend([v.imag,v.real])
    def mean(v):
        return np.mean(v,(-1,-2))
    for ix in (0,2):
        gate = u if same else h[...,ix:ix+1,:]
        movement = u*gate.conj()
        # A displacement shared by shallow and deep locations is *not*
        # a relative timing error. Use the inverse unit rotation and the
        # tangent orthogonal to a radial amplitude change as two controls.
        add(dh*(movement.conj()-abs(movement)))
        add(eh*(movement-abs(movement)))
        add(dh*movement.imag*1j)
        add(dh*(abs(gate)-np.abs(u)))
        meta.extend([mean(movement.real),mean(abs(movement.imag)),
                     mean(abs(movement)-movement.real)])
    return np.stack(proposals,-1),np.stack(meta,-1)

def packet(o,mode,stats=None):
    # All paths have been evaluated at equal physical positions.
    # Ranking of the two refits is inherited from their 40-grid starts.
    st = (None,)*5 if stats is None else stats
    f = V.prepare(o,mode,st[0])
    a,m = V.basis(f,"Transport")
    g = o["first"]
    coarse = A.fold(g,mode,st[1])
    current = o["h"]
    w = current["weight"]
    v,signals = visibility(o["x"],o["w"],a)
    def adapt(z,s):
        if s is None:
            s = z.mean((0,1)),z.std((0,1)).clip(.025)
        z = ((z-s[0])/s[1]).clip(-3.,3.)
        deviations = current["full"][...,C]-a[:,None]
        return np.concatenate([a[...,None]*(z*w[...,None]).sum(1)[:,None,:],
                               np.einsum("nk,nkt,nkl->ntl",w,deviations,z)],-1),s
    acts = (v*w[...,None,None]).sum(1)
    dial,s1 = adapt(signals,st[2])
    # Isolate grid change at fixed parameters from the change induced
    # by the fit. They need not have the same sign.
    e = o["old"]
    u = o["prop"]
    t = current["full"]
    def stack(reverse):
        b1,z1 = phasebank(e,u,w,reverse)
        b2,z2 = phasebank(u,t,w,reverse)
        return np.concatenate([b1,b2],-1),np.concatenate([z1,z2],-1)
    b,z = stack(False)
    d,r = stack(True)
    c,s2 = adapt(z,st[3])
    h,s3 = adapt(r,st[4])
    _,coarse_basis = A.model(coarse,"All")
    low = coarse_basis
    return dict(anchor=a,orig=m,fine=f,coarse=low,observed=acts,visibility=dial,
                move=b,move_context=c,reverse=d,rev_context=h,
                stats=(f["stats"],coarse[2],s1,s2,s3))


def read(root,mode,fold,n=None):
    x,r,y,w,cost = V.J.read(root,mode,fold,n)
    o = V.library(x,r,w,mode)
    o.update(first=H.describe(x,r,mode),outside=r["traces"])
    return o,y[:,C].astype(float)


def directions(u,tag):
    if tag in ("Plain","Spatial","Response","Transport","All","Stack","Tangent","Causal"):
        return V.basis(u["fine"],tag)
    a = u["anchor"]
    cols = [u["orig"]]
    if tag in ("Merged","Multi","Resolved","Wrong","Total"):
        cols.append(u["coarse"])
    if tag in ("Visible","Joint","Resolved","Total","Wrong","NoMove"):
        cols.extend([u["observed"],u["visibility"]])
    if tag in ("Joint","Delay","Total","Wrong","Multi","FullShift"):
        if tag=="Wrong":
            cols.extend([u["reverse"],u["rev_context"]])
        else:
            b = u["move"]
            if tag=="FullShift":
                b = V.compress(b)
            cols.extend([b,u["move_context"]])
    if len(cols)==1:
        raise ValueError(tag)
    return a,np.concatenate(cols,-1)


def combine(chunks):
    fields = {}
    for k,v in chunks[0].items():
        if k=="stats":
            fields[k] = v
        elif k=="fine":
            fields[k] = combine([c[k]for c in chunks])
        elif k=="fold":
            fields[k] = (np.concatenate([c[k][0]for c in chunks]),
                         np.concatenate([c[k][1]for c in chunks]),v[2],
                         tuple(np.concatenate([c[k][3][j]for c in chunks])for j in range(3)))
        else:
            fields[k] = np.concatenate([c[k]for c in chunks])
    return fields


MAIN = ("Transport","Merged","Visible","Delay","Joint","Resolved","Wrong","Total")


def run(root,mode,n,tags=MAIN,regs=(.0003,.002)):
    t = time.process_time()
    o,y = read(root,mode,"fit",n)
    u = packet(o,mode)
    del o
    o,z = read(root,mode,"check")
    v = packet(o,mode,u["stats"])
    del o
    for tag in tags:
        a,b = directions(u,tag)
        c,d = directions(v,tag)
        for lam in regs:
            th = L.weighted(a,b,y,lam,relative=.5)
            h = c+d@th
            cols = [B.status(z[i],h[i])["gain"] for i in
                    (slice(None),slice(0,None,2),slice(1,None,2))]
            print(mode,n,tag,b.shape[-1],lam,*np.round(cols,4),
                  round(time.process_time()-t,2),flush=True)
        del b,d


if __name__=="__main__":
    for m in B.MODES:
        run(Path(sys.argv[1]),m,int(sys.argv[2]),sys.argv[3:] or MAIN)
