"""A conditional transfer from one square to the next with exact nested means.

Separate angular detail and four scalar means on disjoint shells.
One state at each scale carries the area average in each saved interval.
The next state uses a shared temporal response matrix with a learned
mixture of forward, delayed, quadrature and higher order interactions.
Keep alignment of all five reported increments. This is a conditional
map of exterior observations, not a literal conservation law for a PDE.
"""
import numpy as np
import torch
from torch import nn
from ..h20 import joint as J,stream as S,carrier as C

def geometry():
    x,z=np.indices((10,10))
    level=np.minimum(np.minimum(x,9-x),np.minimum(z,9-z)).clip(max=3)
    m=np.eye(4)[level].reshape(100,4)
    a=(m.T/m.sum(0)[:,None])
    full=np.tril(np.ones((4,4)))
    y=(m@full).T
    y/=y.sum(1,keepdims=True)
    # Omega_10 to Omega_4. The final shell is the central patch.
    dy=np.diff(y,axis=0)
    u=np.vstack([y[0],dy])
    inv=np.linalg.inv(u@m)
    if not np.allclose(inv@u,a):raise RuntimeError("inconsistent analysis")
    # The four rows of u are orthogonal. Row 0 is the level,
    # each difference contrasts an inner region and its annulus.
    if not np.allclose(u@u.T,np.diag(np.linalg.norm(u,axis=1)**2)):
        raise RuntimeError("basis")
    v=inv.T@m.T
    if not np.allclose(u@v.T,np.eye(4)):raise RuntimeError("inverse")
    return u,v,y

def build():
    u,v,y=geometry()
    return tuple(torch.tensor(t,dtype=torch.float32)for t in (u,v,y))

class Transport(nn.Module):
    def __init__(self,h,mode):
        super().__init__()
        self.mode=mode
        u,v,y=build()
        for k,a in (("analysis",u),("synthesis",v),("means",y)):
            self.register_buffer(k,a)
        self.emit=nn.Linear(h,20)
        self.scale=nn.Linear(h,4*3)
        self.clock=nn.Linear(h,3*4)
        self.rotate=nn.Parameter(torch.tensor([-.5,-.17,.19,.61]))
        self.drift=nn.Parameter(torch.tensor([.74,-.56,.16,-.085]))
        self.emit.weight.data.mul_(.08)
        self.emit.bias.data.zero_()
        self.register_buffer("times",torch.tensor([-3.5,-1.5,-.5,.5,1.5]))
    def matrix(self):
        # Five increments at irregular times. Center before temporal mixing.
        t=self.times
        dt=t[:,None]-t[None,:]
        a=(.55+.50*self.rotate.tanh())[:,None,None]
        b=(self.drift.tanh()*2.2)[:,None,None]
        phase=b*dt
        kern=(.71*phase.cos()+.68*phase.sin())*(-a*dt.abs()).exp()
        if self.mode=="Even":kern=.71*phase.cos()*(-a*dt.abs()).exp()
        if self.mode=="Static":kern=.71*(-a*dt.abs()).exp()
        if self.mode=="Flip":kern=kern.transpose(1,2)
        return kern/(kern.abs().sum(-1,keepdim=True)+.1)

    def forward(self,h,f):
        # Scale transitions in the local frame where a sign flip changes
        # all time coordinates together. They commute with spatial reindexing.
        u=f.view(*f.shape[:-1],5,100)
        d=u@self.analysis.T
        residue=u-d@self.synthesis
        e=self.emit(h).view(*h.shape[:2],4,5)
        z,w,v=self.scale(h).view(*h.shape[:2],4,3).unbind(-1)
        mix=self.clock(h).view(*h.shape[:2],3,4).softmax(-1)
        kernel=self.matrix().flatten(1)
        transfer=(mix@kernel).reshape(*h.shape[:2],3,5,5)
        def combine(j,s):
            delta=e[...,j,:]+(.25+.75*z[...,j:j+1].sigmoid())*d[...,j]
            if s is None:return delta
            p=(transfer[...,j-1,:,:]@s[...,None]).squeeze(-1)
            m=w[...,j:j+1].tanh()
            r=v[...,j:j+1].tanh()
            drift=s-s.mean(-1,keepdim=True)
            # A signed damping or amplification based on change in the parent.
            q=drift/(.12+J.rms(drift))
            if self.mode=="Linear":r=0.*r
            if self.mode=="Free":m,r=0.*m,0.*r
            return delta+.83*m*p+.26*r*q*delta
        s=combine(0,None)
        a=[s]
        for i in (1,2,3):
            t=combine(i,s)
            a.append(t)
            s=s+t
        v=torch.stack(a,-1)
        if self.mode=="Uniform":
            v=torch.cat([v[...,:1],v[...,1:]*0.],-1)
        return (residue+v@self.synthesis).flatten(-2)

class Readout(nn.Module):
    def __init__(self,orig,h,rule,tail):
        super().__init__()
        self.angle=orig
        self.transfer=Transport(h,rule)
        self.tail=tail
    def field_at(self,h,t,d):
        y=self.angle(h)if self.tail=="direct"else self.angle.field_at(h,t,d)
        return self.transfer(h,y)

class Shell(C.DenseCarrier):
    def __init__(self,label,g=12,h=144):
        rule,front,tail=label.split("-")
        if rule not in ("Move","Even","Linear","Static","Free","Uniform","Level","Shuffle","Flip","NoLevel"):
            raise ValueError(rule)
        super().__init__("First-"+front+"-coherent",g,h)
        self.orig=label
        self.rule=rule
        if tail=="direct":
            self.map=nn.Linear(h,500)
            self.map.bias.data.zero_()
            self.map.weight.data.mul_(.1)
        elif tail!="coherent":raise ValueError(tail)
        self.map=Readout(self.map,h,rule,tail)

def learn(m,w,mask,n,truth):
    y=w[:,S.N:]
    x=w[:,:S.N]
    a,f,_=m.pack(x,mask,n)
    t=f[:,0].reshape(n,5,100)
    b=truth.reshape(n,5,100)
    z=torch.where(mask,x,0.)
    qc=(z-z.sum(1,keepdim=True)/S.BUDGET)*mask
    sd=(qc.square().sum(1,keepdim=True)/S.BUDGET).clamp_min(1.e-16).sqrt()
    obj=lambda p,q,r:(J.rms(p-q)/(.25*r+J.rms(q))).mean()
    base=obj(a,y,sd)+.24*obj(t,b,sd[-n:,None])
    base=base+.06*obj(t[:,2:]-t[:,1:-1],b[:,2:]-b[:,1:-1],sd[-n:,None])
    if m.rule=="NoLevel":return base
    layer=m.map.transfer
    mat=layer.means if m.rule=="Level"else layer.analysis
    def signed(v):
        scale=J.rms(v.flatten(1))+.08*sd[-n:]
        return (v@mat.T)/scale[:,None]
    score=signed(b)
    if m.rule=="Shuffle":
        score=score.reshape(6,n//6,5,4).roll(1,1).reshape_as(score)
    obs=signed(t)
    return base+.37*(obs-score).square().mean()
