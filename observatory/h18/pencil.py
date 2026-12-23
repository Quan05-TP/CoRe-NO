"""Recover transport on a subspace of predictable interior modes.

Spatial maps are learned from the cross-moments with the exterior, instead
of an unrestricted basis fitted to the variance of the hidden field. A
one-frame advance is estimated on these same coordinates. Regression uses
matched windows with the same clock as the training targets.
"""
import math
import numpy as np
import torch
from torch import nn
from ..h15 import coherence,reader,innovation,operator,orbit
from ..h15.source import rms,norm
from ..h17 import ascent,propagation as P
from . import advance

def whiten(g,ridge=.004):
    a,b=torch.linalg.eigh(g)
    return (b*(a.clamp_min(0.)+ridge).rsqrt())@b.T

def recover(cov,g,r=32,kind="Response"):
    """Given joint Gram over exterior X and targets H_i, extract basis U.

    Maximize sum_i || G^{-1/2} E[X H_i^T] U ||_F^2, U^T U=I.
    Windows i share a basis but may have different regressions.
    """
    x=whiten(g)
    xy=x@cov[:,:75,75:]
    score=(xy.mT@xy).sum(0)
    if kind=="Energy":score=cov[:,75:,75:].sum(0)
    eig,v=torch.linalg.eigh(score)
    scales=eig.flip(0)[:r]
    return v.flip(1)[:,:r],scales

def advance_map(now,future,ridge=.008):
    """Closest Frobenius contraction to a damped one-step regression."""
    C=now.T@now
    R=now.T@future
    return contraction(C,R,ridge)
def contraction(C,R,ridge):
    lam=ridge*C.diagonal().mean().clamp_min(1.e-9)
    lag=torch.linalg.solve(C+lam*torch.eye(len(C),dtype=C.dtype,device=C.device),R)
    a,s,b=torch.linalg.svd(lag,full_matrices=False)
    return (a*s.clamp_max(1.))@b


@torch.no_grad()
def subspace(data,r,kind):
    device=data["fit"][0][0].device
    aux=data.get("aux",{})
    if not aux:
        return torch.eye(100)[:,:r],torch.eye(r),torch.ones(r)
    # All five supervised views share this spatial basis and scale.
    C=torch.zeros(5,175,175,device=device,dtype=torch.float64)
    T=torch.zeros(2,100,100,device=device,dtype=torch.float64)
    for i,H in aux.items():
        X=data["fit"][i][0]
        for a,h in zip(X.split(8192),H.split(8192)):
            x,s=norm(a)
            y=(h/s).view(-1,5,100)
            z=y/(.13+rms(y.flatten(1)))[:,None]
            v=torch.cat([x[:,None].expand(-1,5,-1),z],2).transpose(0,1)
            C+=(v.mT@v).double()/len(X)
            u=z[:,1:4].flatten(0,1)
            w=z[:,2:].flatten(0,1)
            T[0]+=(u.T@u).double()/len(X)
            T[1]+=(u.T@w).double()/len(X)
    U,e=recover(C,C[0,:75,:75],r,kind)
    now,cross=U.T@T@U
    A=contraction(now,cross,.016)
    return (U.float().cpu(),A.float().cpu(),e.float().cpu())


class Stage(nn.Module):
    """Advance an observed displacement and a hidden quadrature.

    In support of a signed phase a purely dissipative first-order fit can
    miss a whole family of solutions. Pair the observable with a latent
    quadrature. Compose a fixed contraction, a learned orthogonal exchange
    and a trace-conditioned phase. The same transition is iterated for all
    ages. Use one basis for every depth and both adjacent views.
    """
    def __init__(self,h,r,basis,kind):
        super().__init__()
        self.r,self.kind=r,kind
        u,p,e=basis
        self.head=nn.Linear(h,5*r)
        self.head.weight.data.mul_(.28)
        self.head.bias.data.zero_()
        # Parameterize an orthogonal mixing of the observable modes.
        self.mix=nn.Parameter(torch.zeros(r,r))
        self.delta=nn.Parameter(torch.zeros(r))
        self.carry=nn.Parameter(torch.zeros(r))
        freq=.25+1.32*torch.linspace(0.,1.,r)
        operator.register(self,dict(basis=u,advance=p,power=e,eye=torch.eye(r),freq=freq))

    def propagator(self):
        M=(self.mix-self.mix.T)*.25
        if self.kind=="Separated":M=M*0.
        # Fixed product of plane rotations would also work. Cayley
        # transform on the scale axis has norm one for any real skew M.
        x,_=torch.linalg.solve_ex(self.eye-M,self.eye+M,check_errors=False)
        # Preserve an undamped path and a calibrated transport map.
        if self.kind in ("Separated","NoPrior"):return x
        return x@(.65*self.eye+.35*self.advance)

    def propagate(self,state,q,s,c,d):
        v,w=state
        # The latent quadrature and displacement see the same scaling.
        v=v@q
        w=w@q
        return ((v*c-w*s)*d,(w*c+v*s)*d)

    def forward(self,x,amount):
        v,w,clock,rate,bias=self.head(x).chunk(5,-1)
        velocity=self.freq+.61*self.delta.tanh()
        if self.kind=="Constant":clock=clock*0.
        angle=velocity+.94*clock.tanh()
        damp=torch.exp(-.22*nn.functional.softplus(rate+self.carry))
        q=self.propagator()
        c,s=angle.cos(),angle.sin()
        # The initial state is specified five intervals before the endpoint.
        # Propagate forward to all hidden times from that one earlier state.
        state=(v,w)
        rows=[]
        for j in range(6):
            if amount and j in (0,2,3,4):rows.append(state[0][-amount:]+bias[-amount:])
            if j!=5:state=self.propagate(state,q,s,c,damp)
        a=state[0]+bias
        z=a@self.basis.T
        if not amount:return z,None
        field=torch.stack([*rows,a[-amount:]],2)@self.basis.T
        return z,field.flatten(2)


class Pencil(advance.Advance):
    def __init__(self,name,kind,data,h=192,r=48):
        super().__init__(reader.geometry(name),data["fit"],reader.group(name),"Kinetic",h=h)
        self.kind=kind
        self.advance=Stage(h,r,subspace(data,r,kind),kind)
def build(name,kind,data):return Pencil(name,kind,data)
