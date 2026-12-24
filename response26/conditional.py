"""Learning transfer from conditional innovations in the physical frame.

Regress the unpredictable part of a strip onto upstream errors, then
penalize conditional prediction errors not explained by these paths.
The predictor observes only one exterior history. At no point does a
predicted parent stand in for a measured value.
"""
import torch
from torch import nn
import numpy as np
from . import passage as F
E,J,K,M,L,O,D,C,I=F.E,F.J,F.K,F.M,F.L,F.O,F.D,F.C,F.I

KINDS=("Adaptive","NoPhase","NoBand","Wrong","One","Long","Right","Local",
       "Lead","NoRate","NoShape","Half","Plain","Term","Truth","Full","Gain","Deep",
       "Symmetric","Blind","Simple","Fast","Paired","Quiet","NoClock","Ablate",
       "NoTransport","NoPair","Static","NoBank","NoJoint","NoLoss","Soft","Large",
       "Sparse","Dense","Raw","OneWay","Center","NoMean","Late","Fine","Coarse",
       "Global","Tangent","Mix","Core","Common","Ratio","Early","Reversed",
       "Proportional","High","Tilt","Focused","Hadamard","Scaled","Wide","Direct")


class Model(E.Net):
    def __init__(self,name,mode,w,d,data):
        super().__init__("PairRate",mode,w,d,None)
        self.name=name
        self.register_buffer("stencil",torch.as_tensor(K.stencil(mode)))
        local=name if name in ("Local","Center","Lead","NoRate","NoShape") else "PairRate"
        self.synchronous=L.Present(mode,local,data)
        self.edges=F.Transport(name)
        if name=="Wide":
            self.read=nn.Sequential(nn.Linear(424,512),*(C.Unit(512)for _ in range(4)),
                                    nn.LayerNorm(512),nn.Linear(512,384))
        self.register_buffer("output_index",torch.as_tensor(O.grid(mode)[1]))

    def moves(self,x):
        n=len(x)
        u,f,g,_=self.descriptor(x)
        if self.name=="NoBank":
            u=torch.cat((u[:,:,:256],u[:,:,:168]),-1)
        h=self.read(u)
        v=self.out(h)
        views=torch.gather(v,2,self.output_index[None].expand(n,-1,-1))*f*g[:,None]
        # Native prediction and rate extrapolation are separate tasks.
        # No training label at inference, including the last measured time.
        ref=views.mean(1)
        if self.name in ("Symmetric","Plain"):
            s=h.mean(1)
        else:
            s=h[:,0]
        w=self.edges(s)
        t=F.timing(x,self)
        rate=self.synchronous(x).mean(1).repeat(1,4)
        if self.name=="Ablate":
            rate=rate*0.
        scale=.55
        if self.name=="Soft":
            scale=.3
        if self.name=="High":
            scale=.81
        local=scale*rate
        p=t*ref+(1.-t)*local
        def roi(q):
            return q.detach().index_select(-1,self.core)
        spread=(roi(views)-roi(ref)[:,None]).square().mean(1)
        q=self.probe(torch.cat((h.detach().mean(1),roi(p),roi(p).abs(),spread,
                        roi(ref),roi(local)),1))
        return p,q,ref,views,w,t,local

    def forward(self,x):
        p,q,ref,v,w,t,local=self.moves(x)
        # Base here is the unconstrained finite-horizon reader.
        return p,torch.cat([q,ref,v.flatten(1),w],1)

    def variants(self,x):
        p,q,m,v,w,t,r=self.moves(x)
        return {"base":m,"hold":t*m,"local":r,"half":.5*(p+t*m)}


def weights(name):
    penalty=.35
    pressure=.24
    correction=.18
    if name=="NoLoss":
        correction=0.
    if name=="NoTransport":
        correction=penalty=0.
    if name=="Quiet":
        penalty,correction=.18,.09
    if name=="Large":
        penalty,correction=.74,.4
    if name=="Simple":
        penalty=.1
    if name in ("Global","Full","Dense","Gain"):
        pressure=.43
    if name in ("Early","Late"):
        pressure=.118
    if name=="NoPair":
        pressure=0.
    return penalty,pressure,correction


def loss(p,y,q,net):
    name=net.name
    c=net.core
    s,m,v,w=q.split((9,160,640,384),1)
    v=v.reshape(-1,4,160)
    # Fit the native-step law on the complete bank. Use *deployed*
    # values when teaching whether an action improved over persistence.
    a,b=D.contrast(p.detach()),D.contrast(y)
    ok=(a-b).index_select(2,c).square().mean(2)<b.index_select(2,c).square().mean(2)
    event=nn.functional.binary_cross_entropy_with_logits(
        s[:,6:].reshape(-1,4,3),ok[:,None].float().expand(-1,4,-1))
    base=C.objective(m,y,s[:,:6],net,pair=False)
    if name=="Direct":
        base=C.objective(p,y,s[:,:6],net,pair=False)
    edge,rho,coeff=weights(name)
    aux=((v-y[:,None]).square().mean(-1)+.005).sqrt().mean()
    err=m-y
    energy=lambda u:O.contrast(u).square().mean((1,3))
    risk=energy(err[:,c])/energy(y[:,c]).clamp_min(.00008)
    risk=risk+.18*energy(err)/energy(y).clamp_min(.0002)
    z=err@net.chart.T
    path=net.edges.apply_edges
    def group(q):
        return q.reshape(3,-1,q.size(-1)).square().mean(1)
    def ratio(e,r):
        return (group(e)/group(r).clamp_min(.001)).mean()
    target=z.detach() if name!="Truth" else y@net.chart.T
    # Fit the transfer of the residuals without supplying an extra
    # gradient to the mean through the errors used as labels.
    teacher=path(w,target)-target[:,32:]
    paths=ratio(teacher,target[:,32:])+.045*w.square().mean()
    gate=w.detach() if name!="Gain" else w
    parent=z.detach() if name=="OneWay" else z
    residual=z[:,32:]-path(gate,parent)
    training=ratio(residual,z[:,32:].detach())
    paired=risk[:,1:]
    if name in ("Paired","Dense","Focused"):
        paired=.5*paired+.5*paired[:,:1]
    if name in ("Paired","Full","Hadamard"):
        r0=energy(residual)/energy(z[:,32:].detach()).clamp_min(.0002)
        training=.45*training+.55*r0[:,1:].mean()
    return (base+.044*event+.13*aux+rho*paired.mean()+.033*risk[:,0].mean()
            +edge*paths+coeff*training)


def build(mode,kind,data):
    name=kind.split(".")[-1]
    if name not in KINDS:
        raise ValueError(name)
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Model(name,mode,w,d,data),loss
