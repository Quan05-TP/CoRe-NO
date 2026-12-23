"""An efficient shared propagation dictionary for first and second moments.

Each directed carrier takes a transverse pair from a reference face
through a rotating depth frame, with a shared temporal frequency.
A coherent path has one random displacement for the whole traversal.
The two-dimensional uncertainty is integrated analytically. Amplitudes
remain trajectory-dependent. This formulation contracts the dictionary
once per update, even when decoding many hidden-moment factors.
"""
import math
import torch
from torch import nn
from . import joint as J
from ..h17 import propagation as P

class Dictionary(nn.Module):
    def __init__(self,h,k,kind):
        super().__init__()
        self.kind=kind
        self.k=k
        q,t=P.harmonics(k)
        # Each spatial pair gets incident and returning waves.
        self.register_buffer("shape",(math.pi/10*q.T[:,:,None]*(torch.arange(10)+.5)).cos())
        self.register_buffer("omega",t[:,2])
        self.register_buffer("kappa",t[:,:2].T)
        self.register_buffer("at",torch.tensor([1.,-1.]))
        self.delta=nn.Parameter(torch.zeros(2,k,5))
        self.spin=nn.Parameter(torch.stack((torch.linspace(-.4,.4,k),
                                      torch.sin(torch.arange(k)*2.41)*.12),1))
        self.form=nn.Linear(h,8*k)
        self.form.weight.data.mul_(.17)
        self.form.bias.data.zero_()
        self.action=None

    def generator(self,time,depth):
        dk,dw,dd,ds,dc=self.delta.tanh().unbind(-1)
        k=self.kappa+.44*dk
        rate=self.omega+.31*dw
        spread=.107+.098*dd
        st=.083+.075*ds
        corr=.86*dc
        mode=self.action or self.kind
        if mode=="static":rate=rate*0.
        if mode=="separate":corr=corr*0.
        if mode=="sharp":st,spread=st*0.,spread*0.
        if mode=="flat":k,spread=k*0.,spread*0.
        # [wavelength, carrier, direction, time, depth].
        # Use the common origin at the reference face and the last observation.
        t=time[:,None]
        d=depth*self.at[:,None,None]
        def leg(x):return x[...,None,None,None]
        phi=leg(rate)*t+leg(k)*d
        if mode=="reset":
            var=leg(st)**2*abs(t)+leg(spread)**2*abs(d)
        else:
            sigma=leg(st)*t
            eta=leg(spread)*d
            var=sigma**2+eta**2+2.*leg(corr)*sigma*eta
        envelope=(-.5*var).exp()
        return envelope*phi.cos(),envelope*phi.sin()

    def table(self,time,depth):
        c,s=self.generator(time,depth)
        q=torch.stack([c,s],3)
        a,b=self.spin.tanh().unbind(1)
        mode=self.action or self.kind
        if mode in ("fixed","flat"):b=0.*b
        if mode=="noscale":a,b=a*0.,b*0.
        angle=a[:,None]+.29*b[:,None]*depth
        co,si=angle.cos()[:,None],angle.sin()[:,None]
        # The two columns are orthonormal directions in the transverse basis.
        u,v=(p[:,:,None] for p in self.shape)
        basis=torch.stack((co*u+si*v,co*v-si*u))
        return (q.unsqueeze(-2)*basis[:,:,None,None,None]).reshape(8*self.k,-1)/math.sqrt(2*self.k)

    def field_at(self,h,time,depth):
        return self.form(h)@self.table(time,depth)

class Carrier(J.Moment):
    def __init__(self,kind,g=12,h=144,k=24):
        method,front,tail=kind.split("-")
        super().__init__("-".join((method,front,"phase")),g,h,k)
        self.orig=kind
        self.tail=tail
        self.map=Dictionary(h,k,tail)


class Fast:
    """One encoder pass, only the needed factors for the loss."""
    def pack(self,x,q,count):
        h,p,amp=self.encode(x,q)
        if self.method in ("First","Point"):
            state=h
        else:
            extra=self.extra(h[-count:]).view(count,self.g,2,-1).transpose(1,2)
            state=torch.cat([h,extra.flatten(0,1)],0)
        if self.tail=="direct":f=self.map(state)
        else:f=self.map.field_at(state,self.times,self.depths)
        v=f.gather(2,self.order.expand(len(state),-1,-1))*self.sign[None,:,None]
        left=v[:,:8].mean(1)
        right=v[:,8:].mean(1)
        mu=(left[:len(x)]+p*(right[:len(x)]-left[:len(x)]))*amp
        y=mu[-count:,None]
        if self.method in ("First","Point"):
            rest=y.new_zeros(count,2,500)
        else:
            u=left[len(x):].reshape(count,2,500)
            v=right[len(x):].reshape(count,2,500)
            rest=(u+p[-count:,None]*(v-u))*amp[-count:,None]
        return mu[:,self.center],torch.cat((y,rest),1),amp[-count:]

class DenseCarrier(Fast,Carrier):
    pass

class DenseNeural(Fast,J.Moment):
    pass

def make(kind,g=12):
    tail=kind.split("-")[-1]
    if tail in ("phase","direct","rigid"):
        return DenseNeural(kind,g=g)
    if tail not in ("coherent","fixed","noscale","reset","sharp","flat","separate","static"):
        raise ValueError(tail)
    return DenseCarrier(kind,g=g)

def fast_risk(model,w,q,n,truth):
    """Avoid dormant outputs and duplicated passes in wall-clock trials."""
    y=w[:,J.S.N:]
    x=w[:,:J.S.N]
    core,f,amp=model.pack(x,q,n)
    z=torch.where(q,x,0.)
    xc=(z-z.sum(1,keepdim=True)/J.S.BUDGET)*q
    sd=(xc.square().sum(1,keepdim=True)/J.S.BUDGET).clamp_min(1.e-16).sqrt()
    obj=lambda p,t,s:(J.rms(p-t)/(.25*s+J.rms(t))).mean()
    base=obj(core,y,sd)
    field=f.view(n,3,5,100)
    mu=field[:,0]
    target=truth.view(n,5,100)
    dense=obj(mu,target,sd[-n:,None])
    diff=obj(mu[:,2:]-mu[:,1:-1],target[:,2:]-target[:,1:-1],sd[-n:,None])
    base=base+.24*dense+.06*diff
    if model.method=="First":return base
    if model.method=="Stop":field=torch.cat((field[:,:1].detach(),field[:,1:]),1)
    w1,w2=J.gram(J.normalize(field,amp),model.basis)
    t1,t2=J.gram(J.normalize(target[:,None],amp),model.basis)
    if model.method=="Shuffle":
        # For the new comparison, shuffle only within simulation sources.
        a,b=n//6,6
        def shift(t):return t.reshape(b,a,-1).roll(1,1).reshape_as(t)
        t1,t2=shift(t1),shift(t2)
    if model.method=="Diagonal":
        def diag(t):return t.view(n,30,30).diagonal(dim1=1,dim2=2)
        w1,t1=w1*0.,t1*0.
        w2,t2=diag(w2),diag(t2)
    phase=J.distances(w1,t1,1.).mean()
    space=J.distances(w2,t2,6.).mean()
    return base+.025*((0. if model.method=="Scale"else phase)
                      +(0. if model.method=="Phase"else space))
