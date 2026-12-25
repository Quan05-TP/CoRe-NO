"""Lift time differences into the physical frame of the exterior traces.

Separate the horizontally averaged temperature profile from fluctuations.
The horizontal average does not generate vorticity in the Stokes limit.
For waves the same decomposition separates the vertical carrier from
the cross-aperture variations. Local phase is estimated from a velocity
and its next derivative. Neither channels nor widths assume a system ID.
"""
import torch
from torch import nn
import numpy as np
from continuum25 import intake as I
from escape30 import innovation as V,response as E,interface

NAMES=("Lift","LiftFree","LiftMean","LiftTilt","LiftOnly","LiftWide","LiftCoupled",
       "LiftFast","LiftNoAngle","LiftNative","LiftNoLag",
       "LiftNoSpan","LiftNoPair","LiftHeavy","LiftSmall")


def layout(mode):
    t=I.sites()[I.arrays()[mode]][:72].astype(int)
    coords={tuple(v):k for k,v in enumerate(t)}
    # Each quartet of measurements is a short history at one site.
    idx=np.array([[[[coords[i,j,time]for time in (-3,-2,-1,0)]
                    for i in range(8,12)]for j in pair]for pair in ((4,3),(15,16))])
    # Read both layers at each side. Also expose the 4 additional
    # single time differences to the common trunk via the original map.
    assert idx.shape==(2,2,4,4) and len(np.unique(idx))==64
    c=np.arange(4)
    dct=np.cos(np.pi/4*c[:,None]*(c[None]+.5))
    dct/=np.linalg.norm(dct,axis=1,keepdims=True)
    return torch.tensor(idx,dtype=torch.long),torch.tensor(dct,dtype=torch.float32)


def normalize(v):
    return v/E.root(v,1.e-10)


class Transfer(V.Tendencies):
    def __init__(self,mode,key,data):
        super().__init__(mode,"DynamicSmall" if key=="LiftSmall" else "DynamicCouple",data)
        self.name=key
        self.pair=key!="LiftNoPair"
        self.denom=1.1 if key=="LiftHeavy" else .46
        if key=="LiftFast":self.denom=.08
        self.block=key not in ("LiftFree","LiftOnly")
        if key!="LiftCoupled":
            del self.launch,self.move,self.phase
        idx,dct=layout(mode)
        self.register_buffer("array",idx.flatten())
        self.register_buffer("dct",dct)
        if key!="LiftOnly":self.depth=nn.Linear(128,self.width,bias=False)
        if self.block:
            # Share the learned vertical continuation across
            # horizontal frequencies via a common phase generator.
            self.origin=nn.Linear(128,256,bias=False)
            self.route=nn.Linear(self.width,384)
            self.vertical=nn.Linear(256,160,bias=False)

    def features(self,x):
        if self.name=="LiftNative":
            return super().features(x)
        h,z,r,s=V.normalize(x,self.edge,self.full,self.lift)
        # Vertical reflection changes the sign of a stratified thermal
        # field. Detect that stratification from contrasts alone.
        lev=h[:,:,:72].index_select(2,self.array).reshape(len(x),4,2,2,4,4)
        face=lev.mean((3,4,5))
        signed=(face[:,:,1:2]-face[:,:,:1])
        contrast=signed.abs()
        smooth=((.21-r)*18.).sigmoid()[:,None]
        orient=smooth*torch.sigmoid((contrast-.91)*4.8)
        if self.name=="LiftMean":orient=orient*0.
        sign=1.-2.*orient*self.flip
        high=lev-lev.mean(-2,keepdim=True)
        rate=E.root(high.flatten(2))
        diff=(lev[:,:,:,:1]-lev[:,:,:,1:]).mean((3,4,5))
        spread=(lev.std(dim=4,unbiased=False)).mean((3,4))
        level=torch.cat((h,z),2)*sign
        aux=level@self.white
        gap=r.clamp_min(1.e-8)
        mag=torch.cat((r,(gap.log()*.58).clamp(-8.,1.8),r.sqrt(),
            ((x[:,:8]-x[:,8:16])/s.clamp_min(1.e-10)/gap).abs().mean(1,keepdim=True)),1)
        obs=torch.cat([mag[:,None].expand(-1,4,-1),signed*sign,rate,spread,diff*sign,
                       E.root(aux),E.root(z)],2)
        inp=torch.cat((level,aux,self.mask.expand(len(x),-1,-1),obs),2)
        return inp,sign,s*r*40.

    def contrasts(self,inp):
        # Work on centered level and centered time traces in a basis
        # resolving along-flank frequency. Use normalized series at
        # fixed depth to preserve the phase of weak fluctuations.
        k=inp[:,:,:168].reshape(len(inp),4,2,84)
        a=k.index_select(3,self.array).reshape(len(inp),4,2,4,4,4)
        lev,inc=a.unbind(2)
        osc=lev-lev.mean(3,keepdim=True)
        if self.name=="LiftTilt":osc=osc-osc.mean(2,keepdim=True)
        if self.name=="LiftNoSpan":osc=lev
        h=normalize(osc.flatten(2)).reshape_as(osc)
        v=normalize(inc.flatten(2)).reshape_as(inc)
        if self.name=="LiftNoLag":v=v*0.
        return torch.stack([self.dct@h,self.dct@v],2).flatten(2)

    def outputs(self,x):
        t,sign,mult=self.features(x)
        spatial=self.contrasts(t)
        h0=self.read[0](t)
        if self.name!="LiftOnly":
            h0=h0+.54*self.depth(spatial)
        for layer in self.read[1:]:
            h0=layer(h0)
        h=h0
        v=self.out(h)
        if self.block:
            # An angular update in each latent plane. The harmonics
            # permit one multiscale rotation to explain a phased trace.
            a,b=self.origin(spatial).chunk(2,-1)
            p,s,angular=self.route(h).chunk(3,-1)
            k=(angular*.82).tanh()
            if self.name=="LiftNoAngle":k=k*0.
            nu=2./(1.+k.square())
            c,w=nu-1.,nu*k
            q=torch.cat(((a*c-b*w)*p.tanh(),(b*c+a*w)*s.tanh()),2)
            cond=.16*self.vertical(q)
            if self.name=="LiftWide":cond=2.*cond
            # In LiftCoupled the slower path may compete with a second
            # rotation operating on the full observation vector.
            if self.name=="LiftCoupled":
                u,z=self.launch(t[:,:,:168]).chunk(2,-1)
                g,l,j=self.phase(h).chunk(3,-1)
                j=j.tanh()
                d=2./(1.+j.square())
                c,w=d-1.,d*j
                cond=cond+.12*self.move(torch.cat([(c*u-w*z)*g.tanh(),(c*z+w*u)*l.tanh()],2))
            v=v+cond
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
    net=Transfer(mode,key,data)
    reader=interface.Reader(net,mode,data,key,"New")
    def loss(p,y,q,m):
        return V.loss(p,y,q,m.model)
    return reader,loss
