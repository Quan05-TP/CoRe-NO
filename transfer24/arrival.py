"""Compare phase corrections with static filtering on exactly the same paths.

Only predicted interior time series enter this module. All physical labels
live outside. A new input may be a 75-vector with a learned path bank or a
set of fits of different hidden coefficients to the same observations.
"""
from pathlib import Path
import sys
import numpy as np
from . import directions as D, defect as F, harmonic as H
B = D.B
ARMS = ("Plain","Current","Smooth","Spatial","Causal","Shift","Quarter",
        "Relative","Anchor","Reverse","Assimilate","All")


def grouped(terms):
    # [episode,16,m] -> every column splits into measured-coordinate
    # actions with orthogonal axial or oblique spatial frequencies.
    return np.einsum("ntm,pst->nspm",terms,H.subspaces(),optimize=True).reshape(len(terms),16,-1)


def modal_clocks(v,w):
    t = v.reshape(*v.shape[:-1],4,4,10)
    center = t[...,3:7].reshape(*v.shape[:-1],4,16)
    y = (center*w[...,None,None]).sum(1)
    # The positive-frequency term and its derivative at the requested time.
    # q=(a-c)+i(d-b), value at t=3 is Im(q)/2 and its lag derivative is
    # -Re(q)/2 in radians. Include the instantaneous broad-band tangent.
    a,b,c,d = y.transpose(1,0,2)
    acceleration = d-2.*c+b
    return np.stack([d,d-c,acceleration,.5*(d-b),.5*(c-a)],-1)


def transfer(v,w):
    # Unit amplitude is not assumed. Aggregate unnormalized complex
    # products prior to taking an angle or extrapolating a lag.
    q = H.harmonic(v)
    # q [sample,k,depth,face*4]. Keep four near/far columns per face.
    u = (w[:,:,None,None]*q).sum(1,keepdims=True)
    p = q[...,3:5,:]
    s = u[...,3:5,:]
    anchor = q[...,:1,:]
    mu = u[...,:1,:]
    z = anchor*mu.conj()
    g = p*s.conj()
    r = g*z.conj()
    def rho(a):
        # Suppress phases when either the origin or the arrival is small.
        amp = np.mean(np.abs(a),axis=(1,2,3),keepdims=True)
        return a/(np.abs(a)+.15*amp+1.e-24)
    def linear(a):
        # Element order: lower ray depth 4, lower 5, upper 5, upper 4.
        y = np.concatenate([a[...,:4],a[:,:,::-1,4:]],-2)
        return y.swapaxes(-2,-1).reshape(len(y),q.shape[1],16)
    phases = []
    for t in (rho(z),rho(g),rho(r)):
        # q times the conjugated relative rotation transports arrival
        # phase toward consensus. Also retain the real and imaginary
        # directions independently for a fractional correction.
        c = p*t.conj()
        f = (w[:,:,None]*linear(c)).sum(1)
        phases.extend([.5*f.imag,.5*f.real])
    return np.stack(phases,-1)


def proto(v,w):
    h = (F.gradients(v)*w[:,:,None,None]).sum(1)
    return h,modal_clocks(v,w),transfer(v,w)


def columns(parts,arm):
    h,d,r = parts
    if arm=="Plain":
        return h[...,:0]
    if arm=="Current":
        return h[...,[0]]
    if arm=="Smooth":
        return grouped(h[...,[5]])
    if arm=="Spatial":
        return grouped(h[...,[3,4,5]])
    if arm=="Causal":
        return grouped(d[...,[1,2]])
    if arm=="Shift":
        return grouped(d[...,[4]])
    if arm=="Quarter":
        return grouped(d[...,3:])
    if arm=="Relative":
        return grouped(r[...,4:6])
    if arm=="Anchor":
        return grouped(r[...,:2])
    if arm=="Reverse":
        return grouped(r[...,2:4])
    if arm=="Assimilate":
        return grouped(np.concatenate([h[...,[5]],d[...,1:],r[...,4:6]],-1))
    if arm=="All":
        return grouped(np.concatenate([h[...,3:6],d[...,1:],r],-1))
    raise ValueError(arm)


def fold(h,mode,stats=None,baseline="NoTransit"):
    a,m,s = D.design(h,mode,baseline,stats)
    return a,m,s,proto(h["full"],h["weight"])


def model(x,arm):
    a,v,s,p = x
    return a,np.concatenate([v,columns(p,arm)],-1)


def compare(root,mode,limit,arms=ARMS,regs=(.0003,.001,.003)):
    h,y,_ = D.example(root,mode,"fit",limit)
    a = fold(h,mode)
    del h
    h,z,_ = D.example(root,mode,"dev",384)
    b = fold(h,mode,a[2])
    for arm in arms:
        mu,p = model(a,arm)
        nu,q = model(b,arm)
        for reg in regs:
            t = D.optimize(mu,p,y,reg)
            v = nu+q@t
            f = [B.status(z[l],v[l])["gain"]for l in (slice(None),slice(0,None,2),slice(1,None,2))]
            print(mode,arm,reg,*np.round(f,4),flush=True)


if __name__=="__main__":
    for mode in B.MODES:
        compare(Path(sys.argv[1]),mode,int(sys.argv[2]),sys.argv[3:] or ARMS)
