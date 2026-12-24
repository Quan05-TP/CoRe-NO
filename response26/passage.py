"""Second-moment transport in an observed spatial and temporal frame.

The auxiliary regression sees an interior parent only as a label during
study. At inference both the input to a path and its conditional coefficients
are functions of the same 75 exterior values. The independent path innovations
are not diagonal phase factors. No semigroup assumption on the hidden state.
"""
import numpy as np
import torch
from torch import nn
from . import clock as K
E,J,L,I,O,M=K.E,K.J,K.L,K.I,K.O,K.M
D,C,V=E.D,E.C,E.V

ARMS=("Passage","Parent","Same","Slow","Term","Pass","Half","Loud","Quiet","Deep",
      "Break","Gain","Local","NoPhase","NoBand","Plain","Skip","NoPair","Geometry",
      "Blind","Level","Pure","One","Open","Tight","Right","Nonlinear","NoLoss",
      "Long","Wrong","Full","Thick","Wide","Cold","Loop","Fast","Power","Pulse",
      "Sharp","Core","Direct","Train","OneWay","Reversed","Strong","Light","Weak",
      "NoClock","NoRate","NoShape","Ablate","Inverse","Damped","Soft","Earlier")


def routes(name):
    # Input [5,4,2,4] with columns slow, alternating, cosine and sine.
    # Evaluate every path as a separate function of a single observation.
    loc=np.arange(160).reshape(5,4,2,4)
    # For each depth 2--5, take previous and a second previous point.
    # At depth 2, the fallback path begins on the opposite face.
    lag1=loc[:4]
    lag2=np.concatenate((loc[:1,:,::-1],loc[:3]))
    if name=="Long":
        lag2=np.repeat(loc[:1],4,axis=0)
    if name=="Wrong":
        lag1=loc[[3,2,1,0]]
        lag2=loc[[4,3,2,1]]
    if name=="Reversed":
        lag1=lag1[:,:,::-1]
    if name=="Alternate":
        # Swap both origins. At d=2 preserve two different faces.
        lag1=lag1[:,:,::-1]
        lag2=lag2[:,:,::-1]
    if name=="Right":
        lag2=loc[1:,:,::-1]
    # Real scalar paths for mean / alternating. Shared complex action on
    # the temporal quadrature. Pair low with high transverse wavenumber.
    src=np.stack([lag1,lag2,lag1[...,::-1]],-1)
    quad=src[:,(0,1,3,2)]
    sign=np.array([0.,0.,-1.,1.])[None,:,None,None,None]
    trig=np.broadcast_to(sign,src.shape)
    route=np.stack((src,quad),-1)
    weight=np.arange(4*2*4*4*3).reshape(4,4,2,4,3)
    real=weight[:,(0,1,2,2)]
    imag=np.broadcast_to(weight[:,3:4],real.shape)
    which=np.stack((real,imag),-1)
    u=np.broadcast_to(np.array([1.,.65,.60]),src.shape)
    if name in ("NoBand","One"):
        u=u*np.array([1.,1.,0.])
    if name=="One":
        u=u*np.array([1.,0.,0.])
    if name=="NoPhase":
        trig=trig*0.
    if name=="Inverse":
        trig=-trig
    return route.reshape(128,6),which.reshape(128,6),np.stack((u,u*trig),-1).reshape(128,6)


def timing(x,net):
    joint,alpha,jerk,beta=K.statistic(x,net)
    # A conservative attenuation only on the side of the local clock.
    d=.41 if net.lag==2 else .422
    b=torch.sigmoid(19.*(x.mean(1,keepdim=True)-.244))
    if net.name=="Open":
        d*=.84
    if net.name=="Tight":
        d*=1.14
    if net.name=="NoClock":
        return b*0.+1.
    d=d*(.67+.33*b)
    t=(joint/d.pow(6)).clamp_max(1.)
    return t.square()*(3.-2.*t)


class Transport(nn.Module):
    def __init__(self,name):
        super().__init__()
        left,right,signs=routes(name)
        self.register_buffer("left",torch.as_tensor(left,dtype=torch.long).flatten())
        self.register_buffer("right",torch.as_tensor(right,dtype=torch.long).flatten())
        self.register_buffer("sgn",torch.tensor(signs,dtype=torch.float32))
        self.register_buffer("bias",torch.tensor([.35,0.,0.,0.]).view(1,4,1,1,1))
        self.read=nn.Linear(384,384)

    def forward(self,h):
        w=self.read(h).view(-1,4,4,8,3)
        # Positive ridge fixes a unique linear target for each edge.
        return (.55*w).flatten(1)

    def apply_edges(self,w,z):
        g=w.index_select(1,self.right).reshape(-1,128,6)*self.sgn
        s=z.index_select(1,self.left).reshape(-1,128,6)
        return (g*s).sum(-1)


class Model(E.Net):
    def __init__(self,name,mode,w,d,data):
        # Keep initial parameters fixed in ablations, including the probes.
        super().__init__("PairRate",mode,w,d,None)
        self.name=name
        self.register_buffer("stencil",torch.as_tensor(K.stencil(mode)))
        local=name if name in ("Local","NoRate","NoShape") else "PairRate"
        self.synchronous=L.Present(mode,local,data)
        self.edges=Transport(name)
        self.balance=nn.Linear(384,160)
        self.register_buffer("coord",torch.as_tensor(O.grid(mode)[1]))
        self.oriented=name in ("Geometry","Thick")
        self.gain=.24
        if name in ("Loud","Half","Full"):
            self.gain=.48
        if name in ("Pure","Parent"):
            self.gain=.84
        if name in ("Quiet","Light"):
            self.gain=.11
        if name in ("Plain","Blind","NoLoss","Direct","Train"):
            self.gain=0.
        if name=="Wide":
            self.read=nn.Sequential(nn.Linear(424,448),*(C.Unit(448)for _ in range(4)),
                                    nn.LayerNorm(448),nn.Linear(448,384))

    def readout(self,x):
        n=len(x)
        u,f,g,_=self.descriptor(x)
        h=self.read(u)
        def orient(z):
            return torch.gather(z,2,self.coord[None].expand(n,-1,-1))*f*g[:,None]
        views=orient(self.out(h))
        ref=views.mean(1)
        # Work with predictions in the same physical frame at all depths.
        s=h.mean(1)
        if self.oriented:
            s=h[:,0]
        w=self.edges(s)
        z=ref@self.chart.T
        passed=self.edges.apply_edges(w,z)
        skip=z[:,32:]
        amount=self.gain
        b=self.balance(s)[:,32:]
        if self.name=="Nonlinear":
            amount=amount*1.9*b.sigmoid()
        else:
            amount=amount+0.*b
        moved=amount*(passed-skip)
        update=moved@self.chart[32:]
        raw=ref+update
        clock=timing(x,self)
        local=self.synchronous(x).mean(1).repeat(1,4)
        if self.name=="Ablate":
            local=local*0.
        rate=.56 if self.name!="Damped" else .31
        if self.name=="Power":
            rate=.82
        near=(1.-clock)*local*rate
        p=raw*clock+near
        def roi(q):
            return q.detach().index_select(-1,self.core)
        spread=(roi(views)-roi(ref)[:,None]).square().mean(1)
        q=self.probe(torch.cat((s.detach(),roi(p),roi(p).abs(),spread,roi(near),roi(update)),1))
        return p,q,ref,views,w,raw,clock,near

    def forward(self,x):
        p,q,ref,v,w,raw,t,near=self.readout(x)
        return p,torch.cat([q,ref*t+near,v.flatten(1),w,raw,t],1)

    def variants(self,x):
        p,q,ref,v,w,raw,t,near=self.readout(x)
        return {"plain":ref,"base":t*ref+near,"fast":raw,"current":near,
                "half":.5*(p+t*ref+near),"twice":2.*p-t*ref-near}


def loss(p,y,q,net):
    name=net.name
    c=net.core
    s,m,v,w,raw,t=q.split((9,160,640,384,160,1),1)
    v=v.reshape(-1,4,160)
    base=v.mean(1)
    main=raw if name!="Train" else p
    a,b=D.contrast(p),D.contrast(y)
    ok=(a.detach()-b).index_select(2,c).square().mean(2)<b.index_select(2,c).square().mean(2)
    head=nn.functional.binary_cross_entropy_with_logits(
        s[:,6:].reshape(-1,4,3),ok[:,None].float().expand(-1,4,-1))
    # A fixed physical regression target. Fit cross-depth complex response
    # and a cross-scale edge without having to divide by a noisy parent.
    z=y@net.chart.T
    teacher=net.edges.apply_edges(w,z)-z[:,32:]
    def grouped(z):
        return z.square().reshape(3,-1).mean(1)
    def ratio(e,y):
        return (grouped(e)/grouped(y).clamp_min(.001)).mean()
    anchor=ratio(teacher,z[:,32:])+.045*w.square().mean()
    aux=((v-y[:,None]).square().mean(-1)+.005).sqrt().mean()
    out=C.objective(main,y,s[:,:6],net,pair=False)+.044*head+.13*aux
    # The signed target uses independent coefficients for each sibling.
    risk=D.ratio(D.contrast(main),b,c,name,1)
    weight=.225
    if name in ("Strong","Sharp","Full"):
        weight=.48
    if name in ("Light","Weak"):
        weight=.118
    if name=="NoPair":
        weight=0.
    if name in ("Pulse","Sharp","Strong"):
        risk=.5*risk+.5*risk[:,:1]
    penalty=.18
    if name in ("Loud","Thick","Train"):
        penalty=.45
    if name in ("Blind","NoLoss","Direct"):
        penalty=0.
    return out+penalty*anchor+weight*risk.mean()+.033*ratio((base-y)[:,c],y[:,c])


def build(mode,kind,data):
    name=kind.split(".")[-1]
    if name not in ARMS:
        raise ValueError(name)
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Model(name,mode,w,d,data),loss
