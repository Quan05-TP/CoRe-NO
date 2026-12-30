"""Pilot design using a distribution of unsensed jumps conditional on ordered levels.

The 27 pilot readings are all the information at prediction time. A layout
provides knot addresses only. Labels for all layouts come from simulations.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from reach53.aperture import COMMON,N,GAPS,design
from reach53.horizon_policy import LENGTH
from reach53.choice import FIELDS,features
from reach53.path_policy import channel
from reach53.operator import dense
from .ambiguity_policy import pilot_features
from .brackets66 import Order,positions,QUERY,R
from .layer65 import trace_errors,truth_column,WIDTH,certificate,codebook,intervals,amount
from . import layer65

PRIMARY="Intercept"
NEW=(PRIMARY,"NoAddress","NoInterleave","NoDispersionCost","CoverageOnly")
CONTROL=layer65.LEARN
LEARN=NEW+CONTROL


def occupancy(plan):
    # Assume a jump is uniformly located within one adjacent pilot interval.
    # At a given order the pilot levels bound the jump amplitude. For every
    # subinterval surviving a layout, compute the residual variance of
    # the signed, centered core change. This table is data independent.
    p=positions(plan)
    y=positions(QUERY)
    knots=np.sort(p[:,:COMMON],axis=1)
    endpoints=np.sort(np.concatenate((p,y),1),axis=1)
    u=(endpoints[:,1:]+endpoints[:,:-1])*.5
    width=np.diff(endpoints,axis=1)
    q=(u[:,:,None]<y[:,None]).astype("d")
    z=q[:,:,16:]-q[:,:,:16]
    z-=z.mean(2,keepdims=True)
    energy=(z*z).mean(2)
    at=(p[:,None]<u[:,:,None]).sum(2)
    parent=(knots[:,None]<u[:,:,None]).sum(2)
    # Each subinterval is nested in a single pilot interval. Group by
    # the rank of a hypothetical jump among all of the paid positions.
    bins=len(plan)+1
    row=np.arange(R)[:,None]
    ix=(row*bins+at).ravel()
    weight=np.bincount(ix,weights=width.ravel(),minlength=R*bins)
    energy_y=np.bincount(ix,weights=(energy*width).ravel(),minlength=R*bins)
    hit=np.bincount(ix,weights=(width*(energy>0)).ravel(),minlength=R*bins)
    first=np.stack([np.bincount(ix,weights=(v*width).ravel(),minlength=R*bins)
                    for v in z.transpose(2,0,1)],1)
    norm=np.maximum(weight,1.e-30)
    rank=np.zeros(R*bins,dtype=int)
    rank[ix]=parent.ravel()
    assert (rank[ix]==parent.ravel()).all()
    use=(rank>0)&(rank<COMMON)
    assert np.all(energy_y[~use]==0.)
    r=np.flatnonzero(use)//bins
    k=rank[use]-1
    span=knots[r,k+1]-knots[r,k]
    t=np.stack([energy_y[use]/span,(first[use]**2).mean(1)/norm[use]/span,
                (weight[use]/span)**2,hit[use]/span],1)
    out=np.zeros((R,COMMON-1,4))
    np.add.at(out,(r,k),t)
    assert np.all(out[:,:,1]<=out[:,:,0]+1.e-10)
    return out


def table():
    t=np.stack([np.stack([occupancy(p)for p in design(g)]) for g in GAPS])
    assert np.allclose(t[:,:1,:,:,0],t[:,:,:,:,0])
    assert np.allclose(t[:,:1,:,:,3],t[:,:,:,:,3])
    return t


class Interception(nn.Module):
    def __init__(self,name=PRIMARY,d=112):
        super().__init__()
        self.name=name
        self.order=Order(COMMON)
        powers,book=codebook(N+1)
        self.register_buffer("powers",powers,persistent=False)
        self.register_buffer("book",book,persistent=False)
        packed=table().transpose(2,3,0,1,4).reshape(R,COMMON-1,-1).copy()
        self.register_buffer("lookup",torch.as_tensor(packed,dtype=torch.float32),persistent=False)
        self.local=dense(57,d,d)
        self.summary=dense(FIELDS+3,d,d)
        self.ring=dense(145,d,d)
        self.mid=dense(d,d,d)
        self.track=dense(9,32,16)
        self.rate=dense(16+16,32,1)
        self.term=dense(16+7,32,16)
        self.fusion=dense(d+16*N,144,144)
        self.output=nn.Linear(144,len(book))

    def path(self,x):
        assert x.ndim==2 and x.shape[1]==LENGTH
        obs=x[:,:COMMON]
        gap=x[:,COMMON].long()
        v=obs-obs[:,:1]
        v=v-v.mean(1,True)
        v=v/v.square().mean(1,True).clamp_min(1.e-28).sqrt()
        z=self.order(v,gap)
        span=z["span"].clamp_min(1.e-6)
        width=z["bound"]/span
        eps=z["eps"]/span
        mass=z["step"].relu()/span[:,:,None]
        var=mass.square()
        prob=var/var.sum(2,True).clamp_min(1.e-18)
        delta=z["negative"]/span
        speed=self.order.velocity.abs()[None].expand_as(delta)
        strength=z["center"].square().mean(2).sqrt()/span
        signal=z["linear"].square().mean(2).sqrt()/span
        feat=torch.stack([eps,width,delta.log1p(),speed.log1p(),prob.amax(2),
           var.sum(2).log1p(),signal,strength,z["gap"].log1p()],2)
        u,s=channel(x,True)
        q=torch.cat((s[:,:1],s[:,1:2]*0.,s[:,2:]-s[:,1:2]),1)
        contrast=self.local(torch.cat((torch.cat((u,-u),0),q.repeat(2,1)),1))
        a,b=contrast.chunk(2,0)
        h=(a+b)*.5+self.ring(pilot_features(x))+self.summary(torch.cat((features(x),q),1))
        h=h+self.mid(h)
        modes=self.track(feat)
        adjust=self.rate(torch.cat([modes,h[:,None,:16].expand(-1,R,-1)],2)).squeeze(2)
        beta=(adjust-20.*eps-2.*delta.log1p()).softmax(1)
        if self.name=="NoInterleave":
            beta=beta*0.+1./R
            prob=prob*0.+1./(COMMON-1)
            modes=modes*0.
        # No paid value enters here. Addresses are integrated analytically.
        # Index only the three possible gaps, avoiding a full copy per row.
        lp=self.lookup
        transformed=torch.bmm(prob.transpose(0,1),lp).transpose(0,1).reshape(-1,R,3,N,4)
        index=gap[:,None,None,None,None].expand(-1,R,1,N,4)
        t=transformed.gather(2,index).squeeze(2)
        prior,resolved,size,hit=t.unbind(3)
        residual=(prior-resolved).clamp_min(0.)
        if self.name=="NoDispersionCost":
            residual=residual*0.
            resolved=resolved*0.
        benefit=resolved/(prior+.0001)
        opportunity=torch.stack((prior,resolved,residual,1.-size,hit,benefit,
                                residual.sqrt()),3)
        if self.name=="NoAddress":opportunity=opportunity*0.
        action=self.term(torch.cat((modes[:,:,None].expand(-1,R,N,-1),opportunity),3))
        # Compare the ability to reduce residual ambiguity in the presence
        # of competing routes. Average the nonlinear features over orders.
        mean=(beta[:,:,None,None]*action).sum(1)
        if self.name=="CoverageOnly":h=h*0.
        return self.output(self.fusion(torch.cat((h,mean.flatten(1)),1)))

    def scores(self,x):
        q=self.path(x).softmax(1)
        return amount(q,self.book),q


def factory(name):
    if name in NEW:return Interception(name)
    return layer65.factory(name)


def objective(net,z,weight=.36):
    if net.name not in NEW:return layer65.objective(net,z,weight)
    loss=trace_errors(z)
    widths,labels=intervals(loss,net.powers)
    logits=net.path(z[:,:LENGTH])
    lp=logits.log_softmax(1)
    target=torch.zeros_like(lp).scatter_add_(1,labels,widths)
    mass=widths.sum(1,True)
    # Penalize errors in all pairwise net benefits. Normalize by the
    # common amplitude once per scene, retain the exact size bias.
    delta=amount(lp.exp(),net.book)-amount(target,net.book)/mass.clamp_min(1.e-24)
    pair=(delta-delta.mean(1,True)).square().mean(1)
    nll=-(target*lp).sum(1)
    return (nll+mass[:,0]*(6.*pair+delta.square().mean(1))).mean()
