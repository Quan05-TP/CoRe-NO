"""Learn response directions that transfer their signed exterior improvements.

Public input interface and source targets identical to H117/H118. Each
proposal acts on 20 historical packets and the current packet with shared
weights. The only y values in forward() are at the exterior centers.
"""
import torch
from torch import nn
from . import reader117 as b
from .transfer83 import dense,signed,amp,dot
from .network80 import ctr

ARMS=("Relay145","NoSign145","NoPath145","NoTime145")
M=10
N=20
W=96
K=7


def shift(h):
    # Demeaned consecutive responses at each measured location. A signed
    # update *at a step* has different units from this five-frame path.
    mat=h.unflatten(1,(4,5))
    left=mat[:,:,:-1]
    right=mat[:,:,1:]
    return left,right


def whiten(u):return u/(.05+amp(u))


class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in ARMS
        self.name=name
        self.register_buffer("paired",torch.ones(()))
        self.register_buffer("orient",torch.tensor(0. if name=="NoSign145"else 1.))
        self.register_buffer("use",torch.tensor(0. if name=="NoPath145"else 1.))
        self.register_buffer("order",torch.tensor(0. if name=="NoTime145"else 1.))
        self.register_buffer("flip",torch.tensor(1.))
        self.register_buffer("permutation",torch.arange(20))
        obs,resp=b.p.orbits()
        self.register_buffer("obs",torch.as_tensor(obs))
        self.register_buffer("field",torch.as_tensor(resp))
        self.register_buffer("back",torch.as_tensor(resp.argsort(1).copy()))
        self.register_buffer("prior",torch.tensor([-.7,-1.,-.9,-1.,-.7,-1.,1.8]))
        # The packet dictionary is evaluated separately at all 21 windows.
        # Its signs are odd and its modulation is sign invariant.
        self.descriptor=dense(14+3*K,W,W)
        self.sensor=signed(84+16,96)
        self.elastic=signed(96,16*M)
        self.modulate=dense(W,96,96)
        self.local=signed(97+97+9,48)
        self.path=signed(32,48)
        self.alias=dense(48*4,128,W)
        self.mix=dense(3*W+3*K,128,K+M*2+1)
        self.gate=dense(3*W+M*8,144,M*3)
        self.spatial=signed(96,16)
        self.point=dense(3*W,144,96)

    def temporal(self,h):
        # Evaluate time-antisymmetric, lag-five relational statistics
        # without mixing unrelated corners. A zeroed route is retrained.
        h=h.index_select(1,self.permutation)
        m,d,l=h.split((97,97,9),-1)
        y=torch.cat((m[...,81:],d[...,81:]),-1)
        # m,d include the measured exterior proxy centers. The current
        # target never enters this tape.
        u,v=shift(whiten(self.local(h)))
        a,c=shift(whiten(self.path(y)))
        def mean(z):return z.mean((1,2))
        odd=.5*(u*c-v*a)
        cross=mean(odd)
        even=mean(.5*(u*c+v*a))
        # All temporal features are disabled for the no-time refit.
        feat=torch.cat((self.flip*cross,even,mean(odd.square()),mean((v-u)*(c-a))),-1)
        return self.alias(feat*self.order)

    def forward(self,z,report=False):
        obs,ctx,base,y,h,a=b.read(z)
        values=torch.cat((base,a[:,:,None]),2)
        err=amp(values[:,:N]-y[:,:,None])[...,0]
        mass=amp(y).mean(1)+.03
        risk=err.mean(1)/mass
        scatter=err.unflatten(1,(4,5)).mean(2).std(1,unbiased=False)/mass
        feat=torch.cat((ctx,amp(values)[...,0],amp(values-a[:,:,None])[...,0],
                        dot(values,a[:,:,None])[...,0]),-1)
        tokens=self.descriptor(feat)
        s=self.temporal(h)
        shared=torch.cat((s,tokens[:,:N].mean(1),tokens[:,N]),1)
        near=((tokens[:,:N]-tokens[:,N:]).square().mean(-1)+
              .24*(ctx[:,:N]-ctx[:,N:]).square().mean(-1))
        rho=(-near).softmax(1)
        local=(rho[:,None]@err)[:,0]/mass
        params=self.mix(torch.cat((shared,risk,scatter,local),-1))
        logits,p0,reg,gain=params.split((K,M,M,1),-1)
        w=(logits+self.prior-14.*(.06+risk).log()).softmax(-1)
        reference=(w[:,None,:,None]*values).sum(2)
        external=reference[:,:N]
        # Centered spatial response directions in eight discrete charts.
        q=reference[:,:,self.field]
        u=torch.cat((obs[:,:,self.obs],q),-1)
        v=self.sensor(u)
        net=self.modulate(tokens).tanh()
        hidden=v*(1.+net[:,:,None])
        phi=self.elastic(hidden).unflatten(-1,(M,16))
        # Center each mode before contracting any observation.
        phi=ctr(phi)
        back=self.back[None,None,:,None].expand_as(phi)
        fields=phi.gather(-1,back).mean(2)
        phi=fields/(.12+amp(fields))
        r=y-external
        norm=amp(r)
        v0=(phi[:,:N]*(r/norm)[:,:,None]).mean(-1)
        z0=amp(phi[:,:N])[...,0].square()/(norm+.015)
        # Signed location and time influence after the two-way split.
        # NoSign is retrained with sign erased from residual evidence.
        ds=self.orient*v0+(1.-self.orient)*v0.abs()
        site=ds.unflatten(1,(4,5))
        g=ds.mean(1)
        speed=(rho[:,None]@ds)[:,0]
        shift_site=site.mean(2).std(1,unbiased=False)
        shift_time=site.mean(1).std(1,unbiased=False)
        total=ds.square().mean(1)
        curvature=z0.mean(1)
        denom=curvature+.04+reg.sigmoid()
        # Shrinkage and bias are observable learned transfer functions.
        vec=torch.cat((g,speed,shift_site,shift_time,total,denom.log(),
                       amp(phi[:,N])[...,0],dot(phi[:,N],reference[:,N,None])[...,0]),-1)
        mix,weight,tol=self.gate(torch.cat((shared,vec),1)).chunk(3,-1)
        zeta=.5*mix.sigmoid()
        slope=(1.-zeta)*g+zeta*speed
        threshold=(shift_site+shift_time)*tol.sigmoid()*.35
        signed_gain=slope*(slope.abs()/(slope.abs()+threshold+.008))
        coeff=(1.4*weight.sigmoid()*signed_gain+.18*p0.tanh())/denom
        change=(phi[:,N]*coeff[:,:,None]).sum(1)*self.use
        # Direct contemporaneous response has no linear path to y.
        point=ctr(self.spatial(v[:,N]*self.point(shared)[:,None].tanh()))
        point=point.gather(-1,self.back[None].expand_as(point)).mean(1)
        static=reference[:,N]*(1.+.35*gain.tanh())+.18*point
        pred=ctr(static+change)
        if report:return pred,ctr(static),change,reference[:,N],slope,phi[:,N]
        return pred


def make(name):return Model(name)
