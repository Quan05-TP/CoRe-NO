"""Conditional score vectors and thresholds at observable forecast radii."""
import torch
from torch import nn
from ..h20 import carrier as C,stream as S,joint as J

def mag(y):
    return y.square().mean(-1,keepdim=True).sqrt()

def normalize(x):
    return x/x.square().mean(-1,keepdim=True).clamp_min(1.e-16).sqrt()

def labels(y,r):
    # r [n,j,1], Y [n,16]. Every label is bounded even for an atom at zero.
    q=y[:,None,:]
    s=mag(q)
    d=(s*s+r*r).sqrt()
    return q/d,r/(d+s)

def criterion(h,c,probe):
    return (h*probe).mean(-1,keepdim=True)-c

def step(h,c,r,scale=1.,activate=True):
    # action and certificate. No target data, no sorting across cases.
    z=mag(h)
    e=h/z.clamp_min(1.e-12)
    margin=z-c
    i=(margin*r).argmax(1)
    value=(margin*r).gather(1,i[:,None,:]).squeeze(1)
    j=i.squeeze(1)
    g=torch.arange(len(h),device=h.device)
    q=r[g,j]
    p=e[g,j]
    inc=p*q*scale
    if activate:inc=torch.where(value>0,inc,0.)
    return inc,value,j

def interval(y,u,r):
    h,c=labels(y,r)
    z=(h*u).mean(-1,keepdim=True)
    d=(mag(y[:,None])**2+r**2).sqrt()
    a=r/d*z.square()
    low=z-c
    return low+(6.-4.*2.**.5)*a,low+2.*a

def align(model,x,q):
    # Scale from fast rows and complete signal, invariant to common offsets.
    a=torch.where(q,x,0.)
    v=(a-a.sum(1,keepdim=True)/S.BUDGET)*q
    s=(v.square().sum(1,keepdim=True)/S.BUDGET).clamp_min(1.e-16).sqrt()
    v=J.rms(x[:,:8]-x[:,8:16])
    scale=(v+.005*s)
    return s,scale[:,None]*model.radii

class Rays(nn.Module):
    def __init__(self,kind,g=12,h=144):
        super().__init__()
        rule,front,tail=kind.split("-")
        if rule not in ("Score","Signed","Shuffle","Shared","Joint","Weak","Force"):
            raise ValueError(rule)
        self.kind=kind
        self.rule=rule
        self.g=g
        self.base=C.make("First-"+front+"-"+tail,g=g)
        rs=[.008,.02,.04,.07,.11,.17,.25,.36,.50,.7,1.,1.5,2.4]
        self.register_buffer("radii",torch.tensor(rs).view(1,-1,1))
        self.register_buffer("order",self.base.dst)
        self.register_buffer("sign",self.base.sign)
        # One decoder for the 13 conditional score vectors. One invariant
        # feature summary for their thresholds. Both scale with radius.
        self.write=nn.Linear(h,len(rs)*16)
        self.write.weight.data.mul_(.15)
        self.write.bias.data.zero_()
        self.threshold=nn.Sequential(nn.LayerNorm(h*2),nn.Linear(h*2,64),
                                     nn.SiLU(),nn.Linear(64,len(rs)))

    def orient(self,z,order,p):
        a=z.gather(-1,order.expand_as(z))*self.sign[None,:,None,None]
        left=a[:,:8].mean(1)
        b=a[:,8:].mean(1)
        return left+p[:,None]*(b-left)

    def moments(self,x,q,field=0):
        h,p,amp=self.base.encode(x,q)
        w=self.write(h).view(len(x),self.g,-1,16)
        v=self.orient(w,self.order[None,:,None,:],p)
        k=self.threshold(torch.cat((h[:,:8].mean(1),h[:,8:].mean(1)),1))
        c=k.sigmoid()[:,:,None]
        sd,r=align(self,x,q)
        if self.rule=="Shared":
            v=v.mean(1,keepdim=True).expand_as(v)
        guess=None
        if field:
            t=self.base
            if t.tail=="direct":y=t.map(h[-field:])
            else:y=t.map.field_at(h[-field:],t.times,t.depths)
            guess=self.orient(y[:,:,None],t.order[None,:,None],p[-field:])*amp[-field:,None]
        return v,c,r,sd,guess

    def forward(self,x,q):
        v,c,r,sd,_=self.moments(x,q)
        return step(v,c,r)[0]


def training(model,w,mask,n,truth):
    x,y=w[:,:S.N],w[:,S.N:]
    rule=model.rule
    v,c,r,sd,f=model.moments(x,mask,0 if rule=="Score"else n)
    h,b=labels(y,r)
    error=(v-h).square().mean()+2.*(c-b).square().mean()
    if rule=="Score":return error
    z=f.view(n,5,100)
    t=truth.view(n,5,100)
    dense=(J.rms(t-z)/(.25*sd[-n:,None]+J.rms(t))).mean()
    if rule=="Weak":return error+.2*dense
    # Normalize so that odd moments depend only on direction and relative scale.
    # Their norm is bounded on every window regardless of the signal.
    tr=model.base.basis
    def odd(a):
        s=J.rms(a.flatten(1))
        u=a/(s[:,None]+.12*sd[-n:,None])
        p,k=J.features(u[:,None],tr)
        return p.flatten(1),k.flatten(1)
    h1,h2=odd(t)
    g1,g2=odd(z)
    if rule=="Shuffle":
        def mix(u):return u.view(6,n//6,-1).roll(1,1).reshape_as(u)
        h1,h2=mix(h1),mix(h2)
    skew=(g1-h1).square().mean()+.055*(g2-h2).square().mean()
    if rule=="Force":
        center=z[:,-1].reshape(n,10,10)[:,3:7,3:7].flatten(1)
        aux=(J.rms(center-y[-n:])/(.25*sd[-n:]+J.rms(y[-n:]))).mean()
        return error+.2*dense+.12*skew+.7*aux
    if rule=="Joint":
        a,b=J.gram(J.normalize(z[:,None],sd[-n:]),tr)
        u,v=J.gram(J.normalize(t[:,None],sd[-n:]),tr)
        error=error+.025*((a-u).square().mean()+((b-v)/6.).square().mean())
    return error+.2*dense+.12*skew
