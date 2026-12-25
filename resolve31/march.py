"""A shared propagation law indexed jointly by lag and inward distance.

Each inward-facing patch supplies a short history of spatial modes.
Infer the complex log multiplier in space and time independently for
each mode, then evaluate the entire strip from a single initial state.
Both the clock and the spatial frequency can depend on the exterior.
"""
import torch
from torch import nn
from escape30 import innovation as V,interface
from . import boundary as B


KEYS=("March","MarchFrozen","MarchInstant","MarchLossless","MarchStanding",
      "MarchFree","MarchNoTail","MarchNoMode","MarchNoLift","MarchOnly",
      "MarchThin","MarchDamped")


class Kernel(nn.Module):
    def __init__(self,size,key,r=48):
        super().__init__()
        self.key=key
        self.r=r
        # The first side is the incoming flank. The other is used
        # after reflection, so both faces use exactly the same kernel.
        self.lift=nn.Linear(64,2*r,bias=False)
        self.control=nn.Linear(size,5*r)
        self.mix=nn.Linear(2*r,4,bias=False)
        self.register_buffer("distance",torch.arange(1,11).float().view(1,1,1,10,1))
        self.register_buffer("lag",torch.arange(-1,3).float().view(1,1,4,1,1))
        j=torch.arange(1,r+1).float()/r
        self.register_buffer("prior",(.12+1.75*j.square()).view(1,1,-1))

    def forward(self,h,u):
        block=u.view(*u.shape[:2],2,2,2,4,4)[:,:,:,0]
        # The lifting uses both depths. An exactly computable
        # difference between the two depths retains a normal gradient.
        head=block[:,:,:,0]
        tail=block[:,:,:,1]
        if self.key=="MarchNoTail":tail=head
        z=torch.cat([head,head-tail],2)
        a,b=self.lift(z.flatten(2)).chunk(2,-1)
        f,g,alpha,gain,move=self.control(h).chunk(5,-1)
        # An additive inverse phase step is available even when
        # the dominant joint profile is nearly constant.
        omega=self.prior*(1.+.75*f.tanh())
        wave=self.prior*(1.+.85*g.tanh())+.22*move.tanh()
        if self.key=="MarchFrozen":wave=0.*wave
        if self.key=="MarchInstant":omega=0.*omega
        if self.key=="MarchStanding":
            wave=0.*wave
            omega=0.*omega
        rate=(alpha-1.2).sigmoid()*.60
        if self.key=="MarchLossless":rate=rate*0.
        if self.key=="MarchDamped":rate=rate+.12
        # Construct the temporal phase first. No independent output
        # projection at each lag or depth is learned.
        tau=self.lag*omega[:,:,None,None]
        d=self.distance
        theta=d*wave[:,:,None,None]
        att=(-rate[:,:,None,None]*(d-1.)).exp()
        phase=theta-tau
        c,s=phase.cos(),phase.sin()
        a=(a*gain.sigmoid())[:,:,None,None]
        b=(b*gain.sigmoid())[:,:,None,None]
        v=self.mix(torch.cat([(c*a-s*b)*att,(s*a+c*b)*att],-1))
        return v.transpose(-1,-2).flatten(2)


class Continuation(B.Transfer):
    def __init__(self,mode,key,data):
        super().__init__(mode,"Lift",data)
        self.variant=key
        del self.origin,self.route,self.vertical
        self.march=Kernel(self.width,key,24 if key=="MarchThin" else 48)
        if key=="MarchOnly":del self.out
        if key=="MarchNoLift":del self.depth
        if key=="MarchNoMode":self.name="LiftNoSpan"

    def outputs(self,x):
        t,sign,mult=self.features(x)
        modes=self.contrasts(t)
        h=self.read[0](t)
        if self.variant!="MarchNoLift":
            h=h+.54*self.depth(modes)
        for layer in self.read[1:]:h=layer(h)
        p=self.march(h,modes)
        if self.variant=="MarchOnly":v=p
        else:
            v=self.out(h)
            if self.variant!="MarchFree":v=v+.72*p
        gain=sign*mult[:,None]
        v=v.gather(2,self.undo[None].expand(len(x),-1,-1))*gain
        field=v.mean(1)
        b=v.detach().index_select(2,self.core)
        m=b.mean(1)
        probe=self.probe(torch.cat([h.detach().mean(1),m,m.abs(),(b-m[:,None]).square().mean(1)],1))
        shape=self.head(h.detach()).reshape(len(x),4,self.k,16)
        shape=shape.gather(3,self.inner[None,:,None].expand(len(x),-1,self.k,-1))
        return field,probe,v,(shape*gain[:,:,None]).mean(1)+m[:,None],mult


def build(mode,key,data):
    net=Continuation(mode,key,data)
    reader=interface.Reader(net,mode,data,key,"New")
    def loss(p,y,q,m):
        return V.loss(p,y,q,m.model)
    return reader,loss
