"""Same inputs, H50 bank, matched network capacity and intervention controls."""
import torch
from torch import nn
from interior50 import lift as L
from interval46 import baseline as B

CAPACITY=("WideOdd","WideFree","TrunkOdd","TrunkFree","WideGate","GatedOdd")
ALTER=("Additive","EnergyOnly","NoProduct","SingleChart","NoContrasts","NoFrames")
ALL=CAPACITY+ALTER


class Capacity(L.H.Reader):
    def __init__(self,p,k):
        super().__init__(p,"GroupDeep")
        assert k in CAPACITY
        self.kind=k
        self.odd=k in ("WideOdd","TrunkOdd","GatedOdd")
        self.hastrunk=k in ("TrunkOdd","TrunkFree")
        self.gated=k in ("GatedOdd","WideGate")
        if not self.hastrunk:del self.trunk
        d=672 if self.hastrunk else 736
        if self.gated:
            d=536
            self.body=nn.Sequential(nn.Linear(168,d),nn.LayerNorm(d),nn.SiLU(),
                nn.Linear(d,2*d),nn.GLU(),nn.LayerNorm(d),nn.Linear(d,48))
        else:self.body=B.block(168,d,192 if self.hastrunk else 48)

    def estimate(self,x):
        b,s=B.normalize(x)
        v,bits=self.pack(b)
        z=torch.cat([v,bits],2)
        if self.odd:z=torch.cat([z,torch.cat([-v,bits],2)])
        a=self.body(z)
        if self.odd:
            pos,neg=a.chunk(2)
            a=.5*(pos-neg)
        a=a.reshape(len(b),8,3,-1)
        if self.hastrunk:a=a@self.trunk(self.center).T*.125
        return self.average(a[:,:,None])[:,0],s

    def loss(self,v,_):return B.Objective.loss(self,v,None)


class Alter(L.Lift):
    def __init__(self,p,k):
        super().__init__(p,L.PRIMARY)
        assert k in ALTER
        self.kind=k

    def encode_views(self,b):
        if self.kind=="NoFrames":
            b=torch.cat([b[:,:3]*0.,b[:,3:]],1)
        if self.kind=="NoContrasts":
            b=torch.cat([b[:,:3],b[:,3:]*0.],1)
        o,line,e=super().encode_views(b)
        if self.kind=="EnergyOnly":
            _,bits=self.pack(b)
            e=self.state(torch.cat([o.square().log1p(),line.square().log1p(),bits],2))
        return o,line,e

    def layer(self,cell,o,e):
        common=e.mean(1,True).expand_as(e)
        z=cell.mix(o)
        product=(z*o).asinh()
        if self.kind=="EnergyOnly":product=z.square().log1p()
        if self.kind=="NoProduct":product=product*0.
        context=cell.condition(torch.cat((e,product),-1))
        mod=cell.gate(torch.cat((context,common),-1)).tanh()
        step=z*mod
        # Odd additive residual on a signed linear channel. The additive
        # correction is constrained to be odd by antisymmetrizing a shift.
        if self.kind=="Additive":
            step=.5*((z+mod).tanh()+(z-mod).tanh())
        return o+step,e+context

    def paths(self,b):
        o,line,e=self.encode_views(b)
        u,h=self.layer(self.a,o,e)
        z,t=self.layer(self.b,u,h)
        wave=self.free(z).view(len(b),8,3,16)
        if self.kind=="Additive":
            line=.5*((line+t.tanh()).tanh()+(line-t.tanh()).tanh())
        else:line=line*(1.+t.tanh())
        near=self.normal(line).view_as(wave)
        scores=self.conf(t).view_as(wave)
        idx=self.back[None,:,None,:].expand_as(wave)
        w=scores.gather(3,idx).softmax(1)
        if self.kind=="SingleChart":
            w=w*0.+(torch.arange(8,device=b.device)==0)[None,:,None,None]
        a,c=near.gather(3,idx),wave.gather(3,idx)
        left,right=(a*w).sum(1),(c*w).sum(1)
        y=left+right
        cost=((a+c-y[:,None]).square()*w).sum(1).mean(2)
        aux=torch.cat([cost,y.square().mean(2),(left*right).mean(2)],1).asinh()
        feat=torch.cat([t.mean(1),t.square().mean(1).log1p(),aux],1)
        return y,left,right,self.price(feat.detach()).view(len(y),3,4)


def build(p,k):
    return (Capacity if k in CAPACITY else Alter)(p,k)
