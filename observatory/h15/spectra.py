"""Recover the signed field increment from modal arrival and departure evidence.

A shared dictionary on (space,time) is learned with continuous wave numbers.
Each short and long trace gives a complex projection onto the same carrier.
Its relative phase and coherence determine a signed complex correction. A
single modal response is then advanced to both future times at all queries.
Only acquired samples enter the projections. No solver identity is given.
"""
import math
import numpy as np
import torch
from torch import nn
from . import orbit,quotient,layout
from .operator import register
from .source import rms

def modes(k):
    # The spread of slopes and spatial scales is just initialization.
    t=torch.arange(k).float()+.5
    theta=(t*.61803399%1.)*math.pi*2.
    r=.42+2.23*(t*.41421356%1.)
    x,z=torch.cos(theta)*r,torch.sin(theta)*r
    v=.14+.19*(t*.75487767%1.)
    plume=t>=k//2
    z=torch.where(plume,z*.39,z)
    d=torch.where(plume,(t*.56984%1.-.5)*4*z,r*v)
    return torch.stack([x,z,d],1)

def phase(pos,carriers):
    return pos@carriers.T

class Advance(nn.Module):
    def __init__(self,plan,kind="Spectra",h=160,k=48):
        super().__init__()
        self.kind=kind
        self.k=k
        full=kind not in ("Thermal","Mix","Reflect")
        mat,out,sg=orbit.tables(plan,full)
        if kind=="Mix":
            mat=torch.cat([mat,mat*sg[:,None,None]])
            sg=torch.cat([torch.ones_like(sg),sg])
            out=torch.cat([out,out])
        elif kind=="Thermal":mat=mat*sg[:,None,None]
        else:sg=torch.ones_like(sg)
        coords=quotient.geometry(plan,full)
        self.n,self.s,_=mat.shape
        assert self.s==len(coords)
        # Coordinates centered at future mid-interval. A positive frequency
        # travels forward with phase k*x - w*t.
        coords[:,2]=1.5-coords[:,2]
        dest=torch.as_tensor(layout.CENTER-9.5,dtype=torch.float32)
        dt=torch.tensor([.5,-.5]).repeat_interleave(16)
        queries=torch.cat([dest.repeat(2,1),dt[:,None]],1)
        times=coords[:,2]
        # Split early / recent by the median lag, keeping ties together.
        mid=float(np.median(1.5-plan[:,2]))
        w=(times<=mid).float()
        if w.min()==1:w=(times<mid).float()
        support=mat.abs().sum(2)
        # Normalize by actual counts, including masked symmetric extensions.
        sf=torch.stack((w,1-w),1)
        feature=torch.cat([sf,sf],1).repeat_interleave(k,1)
        norm=(support@sf).clamp_min(1.).rsqrt().repeat(1,2).repeat_interleave(k,1)
        register(self,dict(mat=mat.view(-1,75).T,mask=support,out=out,sign=sg,
            rate=orbit.rates(plan),src=coords,dest=queries,scales=norm,segments=feature,
            init=modes(k),unit=torch.tensor([.2,.2,.035])))
        self.shift=nn.Parameter(torch.zeros(k,3),requires_grad=kind!="Frozen")
        self.phase_read=nn.Linear(6*k,h,bias=False)
        self.entry=nn.Linear(2*self.s+4,h)
        self.layers=nn.ModuleList([nn.Sequential(nn.LayerNorm(h),nn.Linear(h,2*h),
            nn.SiLU(),nn.Linear(2*h,h))for _ in range(3)])
        self.tail=nn.Linear(h,4*k+32)
        self.tail.bias.data.zero_()
        self.tail.weight.data.mul_(.18)

    def carriers(self):
        return self.init+self.unit*self.shift

    def features(self,rows):
        c=self.carriers()
        s=phase(self.src,c)
        x=torch.cat([s.cos().repeat(1,2),s.sin().repeat(1,2)],1)*self.segments
        u,v,p,q=((rows@x)*self.scales).chunk(4,2)
        # Re/Im of normalized coherence between separated time windows.
        den=((1+u.square()+p.square())*(1+v.square()+q.square())).rsqrt()
        r,i=(u*v+p*q)*den,(v*p-u*q)*den
        if self.kind=="NoCross":r=r*0;i=i*0
        f=torch.cat([u,v,p,q,2*r,2*i],-1)
        t=phase(self.dest,c)
        a=torch.cat((t.cos(),t.sin()),1)
        delta=a[16:]-a[:16]
        return f,(u+v)*.5,(p+q)*.5,delta

    def components(self,z):
        k=self.k
        r=rms(z@self.rate)
        r0=rms(z[:,:8]-z[:,8:16])
        stats=torch.cat((r,r0,.25*r.log(),.25*r0.log()),1)
        rows=(z@self.mat).view(len(z),self.n,-1)
        feat,u,v,evolve=self.features(rows)
        a=self.entry(torch.cat([rows,self.mask.expand(len(z),-1,-1),stats[:,None].expand(-1,self.n,-1)],2))
        if self.kind!="Empty":a=a+.22*self.phase_read(feat)
        for layer in self.layers:a=a+layer(a)
        h=self.tail(a)
        gain,rotate,lr,li=h[:,:,:4*k].chunk(4,2)
        direct,mass=h[:,:,4*k:].chunk(2,2)
        re=u*gain-v*rotate+lr
        im=v*gain+u*rotate+li
        if self.kind=="NoRotation":
            re,im=u*gain+lr,v*gain+li
        y=torch.cat([re,im],2)@evolve.T/math.sqrt(k)
        if self.kind=="Empty":y=direct
        elif self.kind!="Strict":y=y+direct
        idx=self.out.expand(len(z),-1,-1)
        s=(r+.002).pow(.73)
        pred=y.gather(2,idx)*self.sign[None,:,None]*s[:,None]
        m=mass.gather(2,idx).softmax(1)
        return (pred*m).sum(1),pred,m

    def forward(self,z):return self.components(z)[0]
