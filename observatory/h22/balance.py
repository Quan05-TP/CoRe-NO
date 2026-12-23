"""Learn the conditional loss surface of a signed multiscale update.

The normalized propagation model predicts a field and its units. Conditioned
only on exterior observations, a small convex potential estimates a two-
dimensional force law for the average and mean-free spatial update jointly.
The training targets are intervention costs and subgradients, even when
the individual trajectory phase cannot be determined.
"""
import torch
from torch import nn
from . import sector as S
from ..h15 import operator
from ..h15.source import rms

RULES=("Balance","BalanceRaw","FlatShare","CommonForce",
       "NoForce","NoBalance","NoParity","ExactShare","IndependentForce",
       "NoAffinity","OneMoment","DirectForce","MeanForce")

def components(y):
    a=y.mean(-1,keepdim=True).expand_as(y)
    return torch.stack([a,y-a],1)

def lift(h,v):
    return (h[:,:,None]*v[:,None,:,None]).flatten(2)

def potential(a,d,w,r,grad=False):
    # Signed plane coordinates in units of the predicted central magnitude.
    # a [B,J,2], d,w [B,J], r [B,R,2]. d is orthogonal distance.
    v=r[:,:,None]-a[:,None]
    dst=(v.square().sum(-1)+d[:,None].square()).clamp_min(1.e-12).sqrt()
    p=w[:,None]/dst
    cost=((dst-(a.square().sum(-1)+d.square()).sqrt()[:,None])*w[:,None]).sum(2)
    if grad:return cost,(v*p[...,None]).sum(-2)
    return cost

def contact(y,u,s):
    # u is an orthonormal basis in spatial RMS.
    a=(y[:,None]*u).mean(-1)
    e=y-(a[...,None]*u).sum(1)
    return a/s,rms(e)/s

def minimize(a,d,w,init,steps=6):
    r=init
    for _ in range(steps):
        dist=((a-r[:,None]).square().sum(2)+d.square()).clamp_min(1.e-10).sqrt()
        v=w/dist
        r=(v[...,None]*a).sum(1)/v.sum(1,keepdim=True)
    return r

def solve(a,d,w,init,common=False):
    if common:
        k=(init.square().sum(1,keepdim=True)).clamp_min(1.e-12).sqrt()
        u=init/k
        b=(a*u[:,None]).sum(-1,keepdim=True)
        distance=((a-b*u[:,None]).square().sum(-1)+d.square()).sqrt()
        return minimize(b,distance,w,k)*u
    return minimize(a,d,w,init)

def evaluate(a,d,w,r):
    # Among zero, uncorrected and corrected actions. Include zero
    # for approximate optimization, never consult an evaluation label.
    cost=potential(a,d,w,r)
    k=cost.argmin(1)
    picked=r.gather(1,k[:,None,None].expand(-1,1,2)).squeeze(1)
    return picked,-cost

def axes(y):
    # Exact RMS orthogonal axes, including a safe basis when a component is zero.
    a=y.mean(-1,keepdim=True)
    level=torch.where(a<0.,-torch.ones_like(y),torch.ones_like(y))
    b=y-a
    b=b-b.mean(1,keepdim=True)
    size=b.square().mean(1,keepdim=True).sqrt()
    backup=torch.ones_like(y)
    backup[:,8:]=-1.
    detail=torch.where(size>1.e-10,b/size.clamp_min(1.e-10),backup)
    basis=torch.stack([level,detail],1)
    radius=torch.cat([a.abs(),size],1)
    return basis,radius

class Receiver(S.Model):
    def __init__(self,mode,fit,kind="Balance",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,fit,"Sector",h,k,depth)
        self.variant=kind
        del self.map
        self.mode=mode
        self.out=nn.Linear(h*4,500)
        self.out.weight.data.mul_(.12)
        self.out.bias.data.zero_()
        n=20+2*len(fit)
        if kind=="ExactShare":
            self.route=nn.Linear(n,4)
            self.route.weight.data.mul_(.4)
            self.route.bias.data.zero_()
        self.atoms=8
        self.cert=nn.Sequential(nn.Linear(n+18+h,96),nn.SiLU(),nn.Linear(96,64),
                                nn.SiLU(),nn.Linear(64,4*self.atoms))
        self.cert[-1].weight.data.mul_(.07)
        self.cert[-1].bias.data.zero_()
        u=torch.tensor([[1.,1.],[1.,1.],[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.],[.2,.2],[1.,1.]])
        operator.register(self,dict(axes=u,offset=torch.tensor([.38,.74,1.4,1.,1.,1.,.77,2.4]),
            grid=torch.tensor([[-1.,-1.],[0.,0.],[1.,1.],[.5,.5],[1.6,1.6],
              [1.,0.],[0.,1.],[1.,-1.],[-1.,1.],[1.,2.],[2.,1.],[.25,1.],[1.,.25]])))

    def carrier(self,z):
        # Product features have normalized affinity <h,h'> <q,q'>.
        x,info,rate=self.coordinates(z)
        p,a,b=self.routing(info)
        if self.variant=="NoParity":p=p*0.+(.0 if self.mode=="Twelve"else 1.)
        if self.variant in ("BalanceRaw","NoBalance"):rate=(info[:,4:5]+.002).pow(.73)
        h=x if self.variant in ("FlatShare","NoAffinity")else S.lifted(x,2.*a)
        for layer in self.layers:
            h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        if self.variant=="NoAffinity":b=b*0.+.5
        if self.variant=="ExactShare":b=S.split_channel(self.route(info),.02)
        v=self.out(lift(h,b))
        signed=v.gather(2,self.order.expand(len(z),-1,-1))*self.sign[None,:,None]
        left=signed[:,:8].mean(1)
        right=signed[:,8:].mean(1)
        f=((1.-p)*left+p*right)*rate
        avg=(1.-p)*h[:,:8].mean(1)+p*h[:,8:].mean(1)
        return f,rate,avg,info,p,a,b,signed

    def law(self,z):
        f,rate,h,info,p,a,b,views=self.carrier(z)
        t=f[:,self.central].detach()
        u,r=axes(t)
        speed=info[:,5:6].detach().clamp_min(.00005)
        # As the forecast vanishes the measuring unit stays positive.
        s=(rms(t)+.12*speed+.04*rate.detach()).clamp_min(1.e-6)
        init=r/s
        v=views[:,:,self.central].detach()
        spread=lambda c:rms(c.std(1,unbiased=False)) / (.01+rms(c.mean(1)))
        features=torch.cat([info,h,p,a,b,init,torch.log(s/speed),
            spread(v[:,:8]),spread(v[:,8:]),(v[:,:8].mean(1)*v[:,8:].mean(1)).mean(1,keepdim=True)/
            (.01+rms(v[:,:8].mean(1))*rms(v[:,8:].mean(1))),
            .15*torch.log(rate+.000001),(rms(t)/speed).clamp_max(12.),torch.log(s)],1)
        # 1+4+4+2+1+2+1+1+1+1=18
        head=self.cert(features.detach()).view(len(z),self.atoms,4)
        pos=init[:,None]*self.axes+2.4*head[:,:,:2].tanh()
        dist=self.offset*torch.exp(2.2*head[:,:,2].tanh())+.015
        weight=head[:,:,3].softmax(-1)
        return f,u,s,init,pos,dist,weight

    def act(self,z):
        f,u,s,r,a,d,w=self.law(z)
        t=solve(a,d,w,r,self.variant=="CommonForce")
        if self.variant=="MeanForce":t=(a*w[...,None]).sum(1)
        if self.variant=="IndependentForce":
            t=torch.cat([minimize(a[:,:,j:j+1],d,w,r[:,j:j+1])for j in (0,1)],1)
        if self.variant=="NoForce"or self.action=="raw":t=r
        v,cost=evaluate(a,d,w,torch.stack([r*0.,r,t],1))
        if self.variant=="NoForce"or self.action=="raw"or self.variant=="MeanForce":v=t
        update=(u*v[...,None]).sum(1)*s
        if self.variant=="NoForce"or self.action=="raw":update=f[:,self.central]
        return f,update,v,cost,r,s

    def forward(self,z):return self.act(z)[1]
    def field(self,z):
        f,y,*_=self.act(z)
        out=f.clone()
        out[:,self.central]=y
        return out

def loss_surface(m,y,u,s,r,a,d,w):
    target,gap=contact(y[:,:16],u,s)
    ones=torch.ones_like(gap)
    probes=m.grid[None]*(.32+.68*r[:,None])
    probes=torch.cat((probes,r[:,None]),1)
    # Each training row supplies a convex loss and subgradients at the
    # same actions. There is no direction annotation from test responses.
    true,grad=potential(target[:,None],gap,ones,probes,True)
    value,g=potential(a,d,w,probes,True)
    difference=(value-true).square()
    slope=(g-grad).square().sum(-1)
    if m.variant=="OneMoment":difference=difference*0.
    if m.variant=="DirectForce":slope=slope*0.
    return difference.mean()+.63*slope.mean()

def objective(m,z,y,n):
    f,u,s,r,a,d,w=m.law(z)
    obj=operator.objective
    if m.variant!="BalanceRaw":
        speed=rms(z[:,:8]-z[:,8:16])
        def obj(v,b):
            q=speed[-len(v):]
            if b.ndim==3:q=q[:,None]
            div=.22*torch.sqrt((q+.000004).clamp(.00003,.9))+.10*q
            return (rms(v-b)/(div+rms(b))).mean()
    loss=obj(f[:,m.central],y[:,:16])
    if n:
        v=f[-n:].view(n,5,100)
        t=y[-n:,16:516].reshape_as(v)
        loss=loss+.29*obj(v,t)+.0725*obj(v[:,2:]-v[:,1:-1],t[:,2:]-t[:,1:-1])
    return loss+.14*loss_surface(m,y,u,s,r,a,d,w)
