"""Two latent propagation directions with independent initial amplitudes.

Fit a second-order dispersion relation from exterior values. A symmetric
pair of sheets admits any initial velocity on non-degenerate modes.
Anisotropic translation, radial waves and flexural dispersion compete
under the same historical extrapolation experiment. Only anonymous
coordinates and the past movie are used for generating candidates.
"""
from functools import lru_cache
import time,sys
from pathlib import Path
import numpy as np
import torch
from . import movie94 as m,state94 as s,generator81 as gen,network80 as net
from .design80 import rms,ctr

FORMS=("Line","LineAlt","LineDiag","LineOblique","Wave","Flex","WaveLow","FlexLow")
MODES=460
STEPS=8
FINAL=3
FLOOR=1.e-6
D=m.D


def numbers(h,g):
    lo,hi,_,_,_=net.keys(g,h.device)
    x=h[:,lo].double()
    y=h[:,hi].double()
    # Only indices 0..3 of each set of five old time packets.
    ix=torch.arange(20,device=h.device).remainder(5)<4
    mid=.5*(x+y)[:,ix]
    diff=(y-x)[:,ix]
    center=mid[...,81:]
    u=center.unflatten(-1,(4,4))
    dx=(u[:,:,2:,1:3]-u[:,:,:2,1:3])*.5
    dy=(u[:,:,1:3,2:]-u[:,:,1:3,:2])*.5
    lap=(u[:,:,2:,1:3]+u[:,:,:2,1:3]+u[:,:,1:3,2:]+u[:,:,1:3,:2]-4.*u[:,:,1:3,1:3])
    grad=torch.stack((dx,dy),-1).flatten(1,3)
    mat=m.transpose(grad)@grad/grad.size(1)
    motion=rms(diff.flatten(1))
    # Limit large ratios when the motion is localized outside the fit.
    speed=(motion/mat.diagonal(dim1=-1,dim2=-2).sum(-1).clamp_min(1.e-50).sqrt()).clamp(.01,4.3)
    flex=(motion/rms(lap.flatten(1))).clamp(.02,8.)
    # Orientation from the change of directional covariance between
    # displacement and its derivative. Whitening accounts for anisotropy.
    vel=diff[...,81:].unflatten(-1,(4,4))
    gx=(vel[:,:,2:,1:3]-vel[:,:,:2,1:3])*.5
    gy=(vel[:,:,1:3,2:]-vel[:,:,1:3,:2])*.5
    g2=torch.stack((gx,gy),-1).flatten(1,3)
    mat2=m.transpose(g2)@g2/grad.size(1)
    I=torch.eye(2,dtype=D,device=h.device)
    inv=torch.linalg.inv(mat+I*(mat.diagonal(dim1=-1,dim2=-2).sum(-1)[:,None,None]*
                               .05+1.e-48))
    e,v=torch.linalg.eigh(inv@mat2@inv)
    axis=v[...,1]
    unit=axis[:,None,:]
    normal=torch.stack((-axis[...,1],axis[...,0]),-1)[:,None]
    dirs=torch.cat((unit,normal,(unit+normal)*.70710678,(unit-normal)*.70710678),1)
    var=(dirs@mat*dirs).sum(-1).clamp_min(1.e-52)
    guess=(motion[:,None]/var.sqrt()).clamp(.018,5.)
    # Damping estimated from the ratio of early to late energies.
    window=ctr(mid).unflatten(1,(4,4)).transpose(1,2)
    shifts=rms(window.flatten(2))
    fall=(shifts[:,0].log()-shifts[:,-1].log())/15.
    return dirs*guess[...,None],speed,flex,fall.clamp(.0,.16)


class Second(m.Basis):
    def initial(self,h,modes,choices,restrict=True):
        item=super().initial(h,modes,(0,),restrict)
        guesses,w,f,d=numbers(h,self.g)
        ix=torch.tensor(choices,device=h.device,dtype=torch.long)
        j=item['indices']
        k=self.k[j]
        r=self.r[j]
        s=torch.zeros_like(r)
        linear=torch.stack((r,s),-1)
        quad=linear*r[...,None]
        a=torch.stack((k,k,k,k,linear,quad,linear,quad),1)[:,ix]
        atom=torch.cat((a,-a),2)
        damp=torch.stack((s,s,s,s,s+1.,r.square(),s+1.,r.square()),1)[:,ix]
        atom=torch.cat((atom,torch.cat((damp,damp),2)[...,None]),-1)
        disp=torch.stack((w,f,.72*w,.72*f),-1)
        start=torch.cat((guesses,torch.stack((disp,disp*0.),-1)),1)
        z=d*0.
        gamma=torch.stack((z,z,z,z,d,.065+z,d,.065+z),-1)
        init=torch.cat((start,gamma[...,None]),-1)[:,ix]
        weight=item["scale"]
        item.update(theta=init,atom=atom,law=ix,indices=j.repeat(1,2),
                    scale=weight.repeat(1,2)*(.5**.5))
        return item


@lru_cache(None)
def basis(g,device,length):
    return Second(g,device,length)


def apply(h,q,g,length,modes=MODES,steps=STEPS,final=FINAL):
    base=basis(g,h.device,length)
    item=base.train(h,choices=tuple(range(len(FORMS))),modes=modes,steps=steps,floor=FLOOR)
    entry=base.choose(item)
    z,v=base.predict(entry,q,refine=final)
    ident=entry['law'].to(v)[:,None].expand_as(v[...,0])
    return z,torch.cat((v,ident[...,None]),-1)


def read(h,q,g,batch=1,lengths=s.LENGTH):
    items=[]
    for a,b in zip(h.split(batch),q.split(batch)):
        z,v=map(lambda u:torch.stack(u,2),zip(*(apply(a,b,g,length)for length in lengths)))
        items.append((z,v))
    z,v=map(torch.cat,zip(*items))
    return z,v
