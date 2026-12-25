"""Linked exterior and interior responses with an explicit observable part.

B maps coefficients to exterior differences and C maps them to interior
increments. Split a full continuation into an exact exterior interpolant
and a learned element of C ker(B). Only 55 independent observed first
differences are imposed, not the complete state. Other measured levels
remain inputs of the learned part.
"""
import numpy as np
import torch
from escape30 import innovation as V,response as E
from inverse29.generators import grid
from .material import MODE


def nodes():
    a=grid(MODE).astype(float)
    lead,lag=V.basis(MODE)[0].numpy()
    assert np.array_equal(a[lead]-a[lag],np.tile([0,0,1],(55,1)))
    return np.vstack((a[lead],a[75:235])),lead,lag


def waves(count=512,style="Joint",orient=0):
    # Paired sin and cos on the whole domain. Opposing directions
    # occur without fixing which face is upstream.
    from scipy.stats import qmc
    assert count%2==0
    u=qmc.Sobol(7,scramble=True,seed=3411227).random_base2(int(np.log2(count//2)))
    assert u.shape[0]==count//2
    p,a,f,b,s,r,m=u.T
    k=.033+3.*p**1.31
    vx=k*np.cos(2.*np.pi*a)
    vy=k*np.sin(2.*np.pi*a)
    w=np.where(b<.55,(.25+1.26*f)*k,(.025+1.13*f)*k*np.cos(2.*np.pi*s))
    t,_,_=nodes()
    i,j,h=t.T.copy()
    if orient&1:i[:55]*=-1.
    if orient&2:j[:55]*=-1.
    dx=i[:,None]*vx+j[:,None]*vy
    dt=(h[:,None]-.5)*w
    if style=="Standing":dx*=0.
    if style=="Static":dt*=0.
    # A finite coherence length is optional. Each row denotes an
    # increment at the stated end time, not a state observation.
    scale=(1.+k**2)**(-.7)
    turn=dx-dt
    packet=(dx-dt+np.pi*(m-.5)*4.)/(.74+5.*s)
    window=np.where(r<.6,1.,np.exp(-.5*packet**2))
    z=scale*window*np.exp(1j*turn)
    w=np.concatenate((z.real,z.imag),1)
    w=w/np.linalg.norm(w,axis=1,keepdims=True)
    obs,strip=w[:55],w[55:]
    if style=="Scramble":
        strip=strip[np.random.default_rng(3411228).permutation(160)]
    return obs,strip


def project(obs,strip,ridge=.0):
    u,s,v=np.linalg.svd(obs,full_matrices=False)
    assert s[-1]>1.e-7
    inv=(v.T*(s/(s*s+ridge)))@u.T
    # The mean of a linear Gaussian law and the family of latent
    # departures that preserve the 55 exterior measurements exactly.
    prior=strip@inv
    null=strip-(strip@v.T)@v
    np.testing.assert_allclose(null@obs.T,0.,atol=2.e-12)
    if ridge==0.:np.testing.assert_allclose(obs@inv,np.eye(len(s)),atol=1.e-10)
    return prior,null,inv


def build(style="Joint"):
    # For every reflected view use the 55 physical differences,
    # including the three older observations on the asymmetric edge.
    L=[]
    for orient in range(4):
        b,c=waves(style=style,orient=orient)
        if style in ("Static","Standing"):b=waves(orient=orient)[0]
        p,n,inv=project(b,c)
        # A single rescaling per view preserves the coefficient
        # interpretation at every output location.
        s=np.mean(np.sum(n*n,axis=1))**.5
        if style=="Unlinked":n=c.copy()
        if style in ("NoPart","Unlinked"):p=p*0.
        L.append((p.T,n.T/s,b.T,inv.T))
    pack={k:torch.as_tensor(np.stack(v),dtype=torch.float32)
          for k,v in zip(("matrix","free","base","inverse"),zip(*L))}
    ends=V.basis(MODE)[0]
    pack.update(ends=ends,undo=torch.as_tensor(E.tables(MODE)["undo"],dtype=torch.long))
    return pack


def verify():
    b,c=waves()
    p,n,inv=project(b,c)
    rng=np.random.default_rng(340104)
    t=rng.normal(size=(27,55))
    q=rng.normal(size=(27,512))
    r=t@inv.T+q-(q@b.T)@inv.T
    np.testing.assert_allclose(t,r@b.T,atol=2.e-11)
    np.testing.assert_allclose(t@p.T+q@n.T,r@c.T,atol=2.e-11)
    a=np.linalg.svd(b,compute_uv=False)
    print("rank",np.linalg.matrix_rank(b),np.linalg.matrix_rank(n),
          "spectral",a[0]/a[-1],"transfer",np.linalg.norm(p,axis=1).max())
