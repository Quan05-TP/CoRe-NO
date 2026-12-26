"""Conditional response on full time stencils and reflected spatial jets."""
import torch
from torch import nn
from span41 import order as O
from pulse38 import cone as C
from relay35 import jets
from . import reference as V, designs as D, aperture as A


def evidence(x):
    # Pair tangential and normal neighbors of each reference sensor,
    # then take normal-odd and side-odd contractions of each pair.
    u,v=x.chunk(2,-1)
    s=(u.square()+v.square()+.005).sqrt()
    z=torch.cat([u/s,v/s],-1)
    y=z.unflatten(-1,(2,2,2))
    f=y[...,0]*y[...,1]
    h=y[...,0,:]*y[...,1,:]
    r=torch.cat([f.flatten(2),h.flatten(2),u*v/s.square(),s.log()],2)
    return z,r


class Channel(O.Order):
    def __init__(self,bank,width=288,rank=320,mode="Channel"):
        super().__init__("OrderDense",None if bank is None else V.bank(bank),width=width,rank=rank)
        self.mode=mode
        self.width=width
        self.rank=rank
        self.register_buffer("patch",C.projections())
        self.register_buffer("planes",C.filters())
        self.register_buffer("pairs",torch.tensor([0,2,0,1,0,1,1,3,2,3,3,2]))
        self.register_buffer("jet",jets.derivative())
        self.register_buffer("pool",jets.pooling())
        self.spatial=nn.Linear(32,2*width+2*rank,bias=False)
        self.phase=nn.Linear(102+121+16+2,width,bias=False)
        self.flow=nn.Linear(2*rank,16,bias=False)
        self.register_buffer("inverse",self.enc.undo.index_select(1,self.enc.core))
        inner=V.guard.D.I.CORE
        take={int(v):i for i,v in enumerate(inner)}
        restore=torch.tensor([[take[int(t)]for t in q]for q in self.inverse])
        self.register_buffer("restore",restore)

    def forward(self,x,extra,actions):
        f,_,sign,unit=self.enc(x)
        ev,z=O.lift(f,self.moments,self.kind)
        norm=A.rms(x-x.mean(1,keepdim=True))
        v=D.ratios(extra,unit,norm)
        edge,side=evidence(v[:,:,8:16])
        if self.mode=="NoSpace":
            v,edge,side=v*0.,edge*0.,side*0.
        # Both signed and invariant terms transfer the extra stencil.
        hid,src=self.spatial(torch.cat([v,edge],-1)).split([2*self.width,2*self.rank],-1)
        r,l=(self.obs(z)+.83*hid).chunk(2,-1)
        wave=f[...,84:168]@self.patch
        spectrum=wave.reshape(len(wave),4,4,12)@self.planes
        phase=C.contrasts(spectrum,self.pairs)
        motion=jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        if self.mode=="NoPhase":phase=phase*0.
        if self.mode=="NoMotion":motion=motion*0.
        which=actions[:,None].expand(-1,4,-1).to(f)
        delta=self.phase(torch.cat([phase,.49*motion,.70*side,which],-1))
        h=self.trunk(self.scale(ev)+1.56*r.tanh()*l.tanh()+.80*delta)
        c,b=(self.source(z)+.94*src).chunk(2,-1)
        a,d,j=self.poles(h).chunk(3,-1)
        mid=c*(a+.24)
        thru=mid+.54*d*self.route(mid)
        end=thru+.38*self.cross(thru)*a
        out=self.response(end)@self.basis.T+.58*self.loose((j+.17)*b)
        act=out.gather(2,self.inverse[None].expand(len(h),-1,-1))*sign
        # Signed quadrature transfer between paired orders.
        m,n=c.chunk(2,-1)
        s,t=d.chunk(2,-1)
        phase=torch.cat([m*s-n*t,m*t+n*s],-1)
        flux=self.flow(torch.cat([phase,mid],-1))
        flux=flux.gather(2,self.restore[None].expand(len(h),-1,-1))*sign
        if self.mode=="NoFlux":flux=flux*0.
        parts=(act+.34*flux)*unit[:,None]
        return parts.mean(1),parts,h.mean(1)
