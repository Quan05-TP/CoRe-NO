"""Signed response updates and conditional reduction in reconstruction cost.

The pre-purchase prediction is shared over all actions. A post-purchase
update can use only one block of 27 new measurements. Both carry the
same change of physical units and sign when rescaling the data.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .array_plan import GAPS,NAMES,K,table,stations
from .frames import frames,transform
from .operator import dense
from .recovery import Step

ARMS=("Update","Direct","Silent","Affine","Separate","Norm","Shared","Dense")
DECIDE=("Bend","Gain","Balance","Adjust","Win","Movement","NoSignal","Plain")


@lru_cache(maxsize=1)
def maps():
    # Order the 16 common stations and 9 new stations within a chart.
    # The canonical extra order is by front-edge, radius and transverse
    # offset. Store the exact coordinates after sorting, including ties.
    xy=frames()
    core=tuple((i,j) for i in range(-2,2) for j in range(-2,2))
    back=np.argsort(transform(core),1)
    axes=[]
    for g in GAPS:
        ctx=transform(stations(g))
        extra=table(g)[:,48:].reshape(K,3,9,3)
        assert (extra[:,:,:,:2]==extra[:,:1,:,:2]).all()
        pos=(extra[:,0,:,:2]+.5)[:,None]@xy.transpose(0,2,1)[None]
        # Sort angles starting at the left face, then increasing radius.
        ang=np.arctan2(-pos[...,1],-pos[...,0])
        radius=(pos**2).sum(-1)
        perm=np.lexsort((radius,ang),axis=2)
        aligned=np.take_along_axis(pos,perm[...,None],2)
        xy0=(np.asarray(stations(g))+.5)[ctx]@xy.transpose(0,2,1)
        assert np.all(xy0==xy0[:1])
        extra_clock=extra[:,:,0,-1]
        assert (extra_clock[:,:,None]==extra[:,:,:,-1]).all()
        axes.append((ctx,perm,aligned/18.,extra_clock))
    common,extra,pos,tc=map(np.stack,zip(*axes))
    return dict(common=common,back=back,extras=extra.reshape(-1,8,9),
                pos=pos.reshape(-1,8,18).astype("f"),tc=tc.reshape(-1,3).astype("f"),
                gaps=np.array(GAPS,"f")/14.)


class Chart(nn.Module):
    def __init__(self):
        super().__init__()
        for name,value in maps().items():
            self.register_buffer(name,torch.as_tensor(value),persistent=False)

    def shared(self,x):
        w=x[:,:48].reshape(-1,3,16)
        mu=w.mean((1,2),True)
        a=w-mu
        unit=a.square().mean((1,2),True).clamp_min(1.e-24).sqrt()
        z=a/unit
        d=torch.diff(z,dim=1)
        rate=(d.square().mean((1,2),True)+1.e-5).sqrt()
        h=torch.cat((z,d/rate),1)
        ix=x[:,48].long()
        order=self.common.index_select(0,ix)
        tracks=h[:,None].expand(-1,8,-1,-1).gather(3,order[:,:,None,:].expand(-1,-1,5,-1))
        tracks=tracks.reshape(-1,8,5,4,4)
        one=torch.diff(tracks,dim=-1)
        two=torch.diff(one,dim=-1)
        v=torch.cat((tracks,one,two),-1).flatten(2)
        obs=torch.stack([self.gaps.index_select(0,ix),x[:,49].log()*.25,
                         rate.view(-1).log()*.25],1)[:,None].expand(-1,8,-1)
        return v,obs,mu,unit,rate,ix

    def paid(self,x,mu,unit,rate,ix):
        j=ix*K+x[:,77].long()
        t=self.tc.index_select(0,j)
        x=(x[:,48:75].reshape(-1,3,9)-mu)/unit
        order=self.extras.index_select(0,j)
        a=x[:,None].expand(-1,8,-1,-1).gather(3,order[:,:,None,:].expand(-1,-1,3,-1))
        dt=torch.diff(t,dim=-1)[:,None,:,None]
        d=torch.diff(a,dim=2)/dt/rate[:,None]
        phi=torch.cat([a,d],2).flatten(2)
        # Clip extreme extrapolations when all 48 common values coincide.
        amp=(phi.square().mean(-1,True)+1.).sqrt()
        meta=torch.cat((self.pos.index_select(0,j),t[:,None].expand(-1,8,-1)/6.,amp.log()*.25),-1)
        return phi/amp,meta

    def project(self,p,v,uniform=False):
        order=self.back[None].expand(len(p),8,16)
        a=p.gather(2,order)
        if uniform:return a.mean(1)
        w=v.gather(2,order).softmax(1)
        return (a*w).sum(1)


class ArrayReader(nn.Module):
    def __init__(self,k,d=176):
        super().__init__()
        assert k in ARMS
        self.k=k
        self.chart=Chart()
        if k=="Dense":
            self.trunk=dense(250,384,384)
            self.out=nn.Linear(384,16)
            return
        self.old=nn.Linear(180,d,bias=False)
        self.line=nn.Linear(45,d,bias=False)
        self.extra=nn.Linear(45,d,bias=False)
        self.first=dense(2*d+3,d,d)
        self.pair=dense(3*d+22,d,d)
        self.transition=Step(d)
        self.next=Step(d)
        self.predict=nn.Linear(d,16,bias=False)
        self.coarse=nn.Linear(d,16)
        self.local=nn.Linear(d,16,bias=False)
        self.propose=nn.Linear(2*d,d,bias=False)
        self.control=nn.Linear(d,d)
        self.vote=nn.Linear(d,16)

    def forward(self,x):
        # [N,48 common | 27 paid | gap | dt | action] or [N,50 common].
        before=x.shape[1]==50
        assert before or x.shape[1]==78
        context=x if before else torch.cat((x[:,:48],x[:,75:77]),1)
        c=self.chart
        v,meta,mu,unit,rate,ix=c.shared(context)
        scale=(unit*rate).view(-1,1)
        if self.k=="Silent" or before:
            e=torch.zeros_like(v[:,:,:45])
            geometry=torch.zeros_like(v[:,:,:22])
        else:e,geometry=c.paid(x,mu,unit,rate,ix)
        if self.k=="Dense":
            g=torch.cat((meta,geometry),2)
            h=torch.cat((v,e),2)
            q=torch.cat([torch.cat((h,g),2),torch.cat((-h,g),2)])
            a,b=self.out(self.trunk(q)).chunk(2)
            return c.project((a-b)*.5,None,True)*scale
        a=self.old(v)
        b=self.line(v.reshape(len(v),8,5,4,9)[:,:,:,0].flatten(2))
        init=self.first(torch.cat([a.square().log1p(),(a*b).asinh(),meta],2))
        z,h=self.transition(a,init,"RelayPlain")
        coarse=c.project(self.predict(z)+self.local(b),self.coarse(h))
        if before or self.k=="Silent":return coarse*scale
        w=self.extra(e)
        corr=(w*z).asinh()
        if self.k=="Separate":corr=corr*0.
        g=self.pair(torch.cat([h,w.square().log1p(),corr,geometry],2))
        f=z+self.propose(torch.cat((z,w),2))*self.control(g).tanh()
        y,r=self.next(f,g,"RelayPlain")
        fine=c.project(self.predict(y)+self.local(b),self.vote(r),self.k=="Shared")
        if self.k=="Affine":
            # Conditional signed projection. Unit normalization is still data-dependent.
            u=self.pair(torch.cat([h*0.,corr*0.,corr*0.,geometry[:,:,:21],
                                   geometry[:,:,21:]*0.],2))
            y=a+self.propose(torch.cat([a,w],2))*self.control(u).tanh()
            fine=c.project(self.predict(y)+self.local(b),self.vote(u))
        if self.k=="Norm":
            # Propagate a nonnegative gain, without a directional update.
            gain=1.+self.control(g).mean((1,2)).tanh()[:,None]
            fine=gain*coarse
        return fine*scale


def lengths(a,tiny=0.):
    return (a.square().mean(-1)+tiny).sqrt()


def mixed(e,tiny=0.):
    return .2*lengths(e,tiny)+.8*lengths(e-e.mean(-1,True),tiny)


def scale(x):
    # Positive and measurable before the choice.
    a=x[:,:48].reshape(-1,3,16)
    return torch.maximum(torch.diff(a,dim=1).square().mean((1,2)).sqrt(),
                         a.flatten(1).std(1)*.08).clamp_min(1.e-4)


def objective(net,batch,weight):
    packet,y=batch[:,:78],batch[:,78:]
    s=scale(packet).view(-1,1)
    d=torch.maximum(s,lengths(y).detach().unsqueeze(-1)/12.)
    post=mixed((y-net(packet))/d,1.e-6)
    if net.k in ("Silent","Direct","Affine","Dense"):return post.mean()
    pre=net(torch.cat([packet[:,:48],packet[:,75:77]],1))
    return (post+.35*mixed((y-pre)/d,1.e-6)).mean()
