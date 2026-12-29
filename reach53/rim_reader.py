"""Angular reconstruction with identifiable odd components.

The first two nonconstant DCT coordinates see only the spatially odd
part of the response. Each antipodal pair returns a directional secant.
The proposed head learns how to combine those secants across time,
radius and angle, reserving their complement for the direct field head.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .frames import dct,objective_pair,risk
from .rim_plan import axes,CORE
from .operator import Update,dense

ARMS=("Diameter","FreeRim","BlendRim","NoTangent","NoLength","SharedRadius",
      "DirectRim","GatedRim")


@lru_cache(maxsize=1)
def matrices():
    a=axes()
    xy=a["xy"][:,:24].reshape(-1,4,6,2)
    r=np.linalg.norm(xy,axis=-1)
    # All 15 within-sector secants are available, across both radii.
    lo,hi=np.triu_indices(6,1)
    h=np.eye(6)[hi]-np.eye(6)[lo]
    dist=np.linalg.norm(xy[:,:,hi]-xy[:,:,lo],axis=-1)
    # RMS bound for a long-wave affine increment: the mean of the
    # 12 directional normal equations recovers the full 2-D gradient.
    p=xy[:,:2].reshape(-1,12,2)
    norm=p/(p*p).sum(-1,keepdims=True)
    lift=norm@(np.asarray(CORE)+.5).T/12.
    assert np.allclose((2.*p.transpose(0,2,1))@lift,(np.asarray(CORE)+.5).T)
    assert np.allclose(dist,dist[:,:1])
    u=dct()[:,1:3].astype("d")
    proj=u@np.linalg.inv(u.T@u)@u.T
    return dict(perm=a["perm"],coords=a["coords"]/16.,back=a["back"],
                diff=h.T,divide=1./dist[:,0],lift=lift@proj,proj=proj,
                radius=np.min(r,axis=(1,2))[:,None])


class Frame(nn.Module):
    def __init__(self):
        super().__init__()
        for key,a in matrices().items():
            self.register_buffer(key,torch.tensor(a,dtype=torch.long if a.dtype.kind=='i'
                                              else torch.float32),persistent=False)

    def forward(self,p):
        assert p.ndim==2 and p.shape[1]==78
        n=len(p)
        code=p[:,75].long()
        step,dt=p[:,76:77],p[:,77:78]
        vals=p[:,:75].reshape(-1,3,25)
        a=vals-vals.mean((1,2),keepdim=True)
        unit=a.square().mean((1,2),keepdim=True).clamp_min(1.e-28).sqrt()
        x=a/unit
        delta=x.diff(dim=1)
        rate=(delta.square().mean((1,2),keepdim=True)+.000004).sqrt()
        v=torch.cat((x,delta/rate),dim=1)
        scale=(unit*rate).flatten(1)/step
        pos=self.coords.index_select(0,code)
        perm=self.perm.index_select(0,code).reshape(n,1,-1)
        z=v.gather(2,perm.expand(-1,5,-1)).view(n,5,8,25).transpose(1,2)
        # A graph over the four faces. Edges are actual physical secants.
        side=z[...,:24].reshape(n,8,5,4,6)
        gradient=side@self.diff
        gradient=gradient*self.divide.index_select(0,code)[:,None,None,None,:]
        power=gradient.square().mean((-1,-2))
        signal=side.square().mean((-1,-2))
        k=(power/signal.clamp_min(.001)+.0009).sqrt()
        tangent=gradient/k[...,None,None]
        radius=self.radius.index_select(0,code)
        timing=torch.cat((step-1.,.25*dt.log(),rate.flatten(1).log()*.25,radius/16.),1)
        meta=torch.cat((pos.flatten(2),timing[:,None].expand(-1,8,-1)),2)
        return z,scale,meta,k,tangent,self.lift.index_select(0,code)

    def backmap(self,x):
        return x.gather(2,self.back[None].expand_as(x))


def correction(z,k,lift,weights):
    """Signed angular l=1 contribution in each chart."""
    odd=z[...,:12]-z[...,12:24]
    # Normalize each chart by the local gradients. The gain can change
    # sign on opposite sides of a zero of the radial transfer.
    coeff=(odd*weights/(k[...,None]+.03)).sum(2)
    return torch.bmm(coeff,lift)


class Rim(nn.Module):
    def __init__(self,arm,d=192):
        super().__init__()
        assert arm in ARMS
        self.name=arm
        self.obs=Frame()
        if arm=="GatedRim":
            self.mlp=nn.Sequential(nn.Linear(484,480),nn.LayerNorm(480),nn.SiLU(),
                nn.Linear(480,960),nn.GLU(),nn.LayerNorm(480),nn.Linear(480,16))
            return
        self.raw=nn.Linear(425,d,bias=False)
        self.local=nn.Linear(30,d,bias=False)
        self.state=nn.Sequential(nn.Linear(2*d+59,d),nn.LayerNorm(d),nn.SiLU())
        self.first,self.second=Update(d),Update(d)
        self.free=nn.Linear(d,16,bias=False)
        self.edge=nn.Linear(d,16,bias=False)
        self.vote=dense(d,96,16)
        self.rule=nn.Linear(d,60)
        with torch.no_grad():
            self.rule.weight.mul_(.1)
            self.rule.bias.zero_()

    def estimate(self,p):
        z,scale,meta,k,tangent,lift=self.obs(p)
        if self.name=="NoLength":k=torch.ones_like(k)
        if self.name=="NoTangent":tangent=tangent*0.
        g=torch.cat((meta,.25*k.log()),-1)
        features=torch.cat((z.flatten(2),tangent.flatten(2)),2)
        if self.name=="GatedRim":
            a=self.mlp(torch.cat((features,g),2))
            b=self.mlp(torch.cat((-features,g),2))
            body=self.obs.backmap((a-b)*.5).mean(1)
        else:
            x=self.raw(features)
            a=self.local(z[...,:6].flatten(2))
            h=self.state(torch.cat((x.square().log1p(),(x*a).asinh(),g),-1))
            x,h=self.first(x,h,"NoProduct")
            x,h=self.second(x,h,"NoProduct")
            charts=self.free(x)+self.edge(a*(1.+h.tanh()))
            votes=self.obs.backmap(self.vote(h))
            body=(self.obs.backmap(charts)*votes.softmax(1)).sum(1)
            w=self.rule(h).reshape(len(x),8,5,12)
            if self.name=="SharedRadius":w=w.mean(-1,True).expand_as(w)
            adjust=self.obs.backmap(correction(z,k,lift,w)).mean(1)
            first=body@self.obs.proj
            if self.name in ("FreeRim","DirectRim"):body=body+0.*adjust
            elif self.name=="BlendRim":body=body+adjust
            else:body=body-first+adjust
        alpha=k[:,0,3:].mean(-1,keepdim=True).clamp(.04,2.).sqrt()
        if self.name=="DirectRim":alpha=torch.ones_like(alpha)
        dc=body.mean(-1,True)
        return dc+(body-dc)*alpha,scale

    def forward(self,p):
        output,scale=self.estimate(p)
        return scale*output


def objective(net,data,weight=.36):
    output,scale=net.estimate(data[:,:78])
    y,b=objective_pair(data[:,78:],output,scale)
    a=risk(y-y.mean(-1,True),b-b.mean(-1,True))
    return (.8*a+.2*risk(y,b)).mean()


def build(name):
    return Rim(name)
