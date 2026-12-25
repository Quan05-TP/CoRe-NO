"""Local response matrices conditioned on a single observed history.

Fit temporal and spatial transport by paired differences. A sensor
perturbation `dx` is carried by an input-dependent response matrix
J(h). Constrain average endpoint sensitivity by predicting the
signed response difference in addition to fitting the nominal field.
No test pair, field or physical identifier is required at deployment.
"""
import torch
from torch import nn
from .response import History, O, C
from . import generators as G


def mix(data,mode,n,seed=9544667,quota=4):
    extra=G.bank(mode,n,data[0].device,seed)
    out=[]
    for k,v in enumerate(data):
        order=(0,2,1)
        q=extra[order[k]]
        q=q[torch.arange(len(v)//quota,device=v.device)%len(q)]
        # Interleave one extra quartet for each quota-1 study quartets.
        if len(v)%quota:raise ValueError("quota")
        table=v.clone()
        table[quota-1::quota]=q
        out.append(table)
    return out


class Directed(History):
    def __init__(self,mode,style,data):
        super().__init__(mode,style,data)
        # One-factor controls share Wave initialization, scales, widths
        # and losses except for the recorded intervention.
        edge=style in ("Wave","NoLink","NoSecant","NoEdge","NoTie","NoGate","WaveWide")
        self.regular=edge or style in ("Stable","Pair","Pure","Unpaired","Single","Driven","Off","Ratio","Wave")
        self.ctx=style in ("Constant","Local","Adjoint","Reciprocal","Level","Relative","Ground")
        self.ramp=style in ("Free","Change","NoPrior","Scaled","Wide","Main","Pulse")
        self.reg=self.regular or self.ctx or self.ramp
        self.link=style not in ("Off","NoChange","Unpaired","Constant","Pure","Free")
        if style in ("NoLink","NoSecant"):self.link=False
        self.edgeonly=edge and style!="NoEdge"
        self.projected=style in ("Scaled","Relative","Ratio")
        self.noinit=style in ("Ground","Main","Pure","Scaled","Pulse","Wave","Unpaired","Stable")
        self.cost={"Change":.30,"Driven":.32,"Pair":.075,"Reciprocal":.024,"Relative":.045,
                   "Wide":.042,"Main":.075,"Pulse":.045,"Wave":.043}.get(style,.09)
        self.tied=style not in ("Local","Free","Off","NoChange","Unpaired")
        self.regress=style in ("Stable","Pair","Reciprocal","Pulse","Wave")
        if edge:
            self.noinit=True
            self.regress=True
            self.cost=.043
            self.tied=style!="NoTie"
        if self.direct:return
        width=self.gain.in_features
        rank=self.gain.out_features
        if self.joint and self.reg:
            self.directout=nn.Sequential(nn.Linear(width,rank),nn.SiLU(),nn.Linear(rank,160))
        if self.reg:
            self.reduce=nn.Linear(84,rank,bias=False)
            if self.ctx:
                self.gain=nn.Linear(width,rank)
            del self.carry

    def train_read(self,x):
        if not self.reg or self.direct:
            p,q=super().train_read(x)
            return p,q
        z,f,g,rate,prob=self.codes(x)
        h=self.trunk(z)
        b=z[:,:,84:168]
        v=z[:,:,:84]
        local=v@self.station
        signal=b if not self.edgeonly else (v-local)/rate[:,None].clamp_min(.06)
        amp=self.gain(h)
        if self.regress:amp=amp.tanh()
        if self.style in ("Constant","NoGate"):amp=amp*0.+1.
        act=self.reduce(signal)
        op=self.send(amp*act)
        a=.35 if self.regular else (.58 if self.ctx else .48)
        base=self.directout(h)
        init=0. if self.noinit else v@self.slope[0]
        out=init+base+a*op
        mult=g*40.*((.47+.53*rate/.52).clamp(.22,1.95))
        perm=self.undo[None].expand(len(x),-1,-1)
        def restore(y):
            return y.gather(2,perm)*f*mult[:,None]
        views=restore(out)
        p=views.mean(1)
        r=views.detach().index_select(-1,self.core)
        s=r.mean(1)
        q=self.probe(torch.cat([h.detach().mean(1),s,s.abs(),(r-s[:,None]).square().mean(1),
                                r.amax(1)-r.amin(1)],1))
        values=[q,views.flatten(1)]
        if self.training and self.link:
            # Grouping is confined to a training-only auxiliary loss.
            # The nominal response always depends only on its own row.
            carrier=act*(f*mult[:,None])
            fwd=torch.roll(carrier.view(-1,4,*carrier.shape[1:]),1,1).flatten(0,1)
            displacement=carrier-fwd
            weights=amp
            if self.tied:
                back=torch.roll(amp.view(-1,4,*amp.shape[1:]),1,1).flatten(0,1)
                weights=(weights+back)*.5
            dy=self.send(displacement*weights).gather(2,perm).mean(1)
            values.append(dy)
        return p,torch.cat(values,1)


def objective(p,y,q,net):
    loss=O.loss(p,y,q[:,:646],net)
    if net.direct or not net.reg or net.style=="NoSecant":
        return loss
    c=net.core
    select=lambda t:t.index_select(1,c)
    a,b=(O.contrast(select(t))for t in (p-y,y))
    e=b.square().mean(-1)
    d=e[:,:,1:]+.00009*e[:,:,:1]+.000002
    r=a[:,:,1:].square().mean(-1)/d
    if net.projected:
        loss+=.18*torch.log1p(r).mean()
    elif net.style!="Unpaired":
        loss+=.18*(r+.001).sqrt().mean()
    if net.link:
        prev=torch.roll(y.reshape(-1,4,160),1,1).flatten(0,1)
        diff=y-prev
        target=select(diff)
        err=select(q[:,646:]-diff)
        power=target.square().mean(-1)
        scale=select(y).square().mean(-1)
        factor=power+.0001*scale+2.e-5
        energy=err.square().mean(-1)
        penalty=torch.log1p(energy/factor)
        loss+=net.cost*penalty.mean()
    return loss


def build(mode,kind,data=None):
    return Directed(mode,kind.split(".")[-1],data),objective
