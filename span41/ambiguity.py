"""Local compatibility audit on a simulated state, not on any assessment query.

Linearization by paired nonlinear time integrations.
The initial temperature may move inside a finite-energy smooth ellipsoid.
The alternative initial states both induce their own velocity changes.
Withhold the entire center, then reveal individual additional exterior
measurements and compare information in the least seen directions.
"""
import math
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import rolls
from inverse29.generators import grid
from frontier36 import risk


def make(s,nz,r=7,m=9):
    # Real coefficient changes of bounded polynomial and Fourier degree.
    # Normalize in the physical channel, so that the coefficient ball
    # controls the spatial L2 norm of the initial perturbation.
    vec=[]
    for j in range(r):
        for k in range(m):
            for d in range(1 if k==0 else 2):
                norm=(1.+(j/6.)**2+(k/6.)**2)
                if k==0:norm=norm/math.sqrt(2.)
                vec.append((j,2*k+d,1./norm))
    base=torch.zeros((len(vec),s.n-2,s.m*2),device=s.device,dtype=s.dtype)
    for i,(j,k,a)in enumerate(vec):base[i,j,k]=a
    idx=s.xyz
    core=risk.geometry(s.device)[3]
    inputs=idx[:75]
    # Candidate observation points on the original 20 by 20 plane.
    seen=set(tuple(map(int,u)) for u in inputs.tolist())
    rows=[]
    for t in (-3,-2,-1,0):
        for i,j in np.ndindex(20,20):
            if 5<=i<15 and 5<=j<15:continue
            if (i,j,t) not in seen:
                rows.append((i,j,t))
    rest=torch.tensor(rows,device=s.device,dtype=torch.long)
    pos=torch.cat((inputs,idx[75:235][core],idx[235:][core],rest))
    return base,pos,rest


def observe(s,initial,z,pos,nz,steps,add=True):
    n=len(z)
    a,b,c=initial
    y=a.expand(n,-1,-1),b.expand(n,-1),c+z
    old=None
    frames=[]
    for i in range(6*steps+1):
        if not i%steps:frames.append(s.read(y,nz))
        if i<6*steps:y,old=s.step(y,old)
    cube=torch.stack(frames,1)
    f=pos if add else pos[:107]
    i,j,t=f.T
    q=cube[:,t+4,i,(j+nz)%int(3*nz)]
    return torch.cat((q[:,:75],q[:,75:91]-q[:,91:107],q[:,107:]),1)


def operator(s,initial,nz,steps,h=.000001,chunk=12,r=7,m=9):
    # Two-sided linearization with a separate finite-amplitude check below.
    # Propagate the exact nonlinear updates, including the initial startup.
    e,p,rest=make(s,nz,r,m)
    A=[]
    for u in e.split(chunk):
        z=torch.cat([u,-u])*h
        v=observe(s,initial,z,p,nz,steps)
        plus,minus=v.chunk(2,0)
        A.append((plus-minus)/(2.*h))
    a=torch.cat(A).T.contiguous()
    return a[:75],a[75:91],a[91:],e,p,rest


def worst(A,B):
    """Exact optimum in the kernel for the linearized system."""
    _,d,w=torch.linalg.svd(A,full_matrices=True)
    n=int((d>d.amax()*1.e-11).sum())
    sub=w[n:].T
    _,weight,u=torch.linalg.svd(B@sub,full_matrices=False)
    axis=sub@u[0]
    return axis,weight,n,sub


def plan(A,B,C,added=8):
    # Greedy removal of total squared gain on the remaining nullspace.
    _,_,_,sub=worst(A,B)
    out=[]
    chosen=[]
    for i in range(added+1):
        b=B@sub
        gain=torch.linalg.svdvals(b)
        out.append([float(gain[0]),float(gain.square().sum())])
        if i==added:break
        c=C@sub
        energy=c.square().sum(1)
        val=(c@b.T).square().sum(1)/energy.clamp_min(1.e-23)
        if chosen:val[chosen]=0.
        idx=int(val.argmax())
        chosen.append(idx)
        _,_,tail=torch.linalg.svd(c[idx:idx+1],full_matrices=True)
        sub=sub@tail[1:].T
    return chosen,out


@torch.no_grad()
def example(ra=8.e5,nz=20,steps=6,device="cpu",seed=411003,burn=128,add=8,
            init=None,eps=(.0001,.001,.005,.02),size=(64,96),chunk=12,**kwargs):
    s=rolls.Layer(ra,.005,device,size,torch.float64)
    if init is None:
        init=s.random(seed,1)
        h=None
        for _ in range(burn):init,h=s.step(init,h)
    A,B,C,e,p,candidates=operator(s,init,nz,steps,chunk=chunk,**kwargs)
    axis,gains,n,sub=worst(A,B)
    edge=axis@e.flatten(1)
    edge=edge.view(1,*e.shape[1:])
    assert (A@axis).norm()/(A.norm()+1.e-16)<5.e-9
    amps=edge.new_tensor([0.]+[sgn*v for v in eps for sgn in [1.,-1.]])
    f=observe(s,init,amps[:,None,None]*edge,p,nz,steps)
    whole=f[1::2]-f[2::2]
    rx,ry=whole[:,:75],whole[:,75:91]
    _,curve=risk.strengths(f[:1,:75],risk.geometry(s.device))
    # A per-report uniform tolerance of half the maximum observed
    # difference admits the midpoint as the same noisy sensor history.
    base=float(f[:1,75:91].square().mean().sqrt())
    results=[]
    for j,t in enumerate(eps):
        radius=float(rx[j].abs().amax())/2.
        floor=float(ry[j].square().mean().sqrt())/2.
        results.append(dict(epsilon=t,tolerance=radius,hidden=floor,
                    relative=floor/max(base,1.e-30),maximum=float(whole[j,91:].abs().amax())/2.))
    chosen,path=plan(A,B,C,add)
    sample=candidates[chosen].tolist()
    batch=dict(ra=ra,nz=nz,steps=steps,seed=seed,burn=burn,unknowns=A.shape[1],
        rank=n,visible=75,nullity=len(axis)-n,base=base,fluctuation=float(curve),
        gain=float(gains[0]),calculation=results,locations=sample,quality=path)
    return batch
