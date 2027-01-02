"""Recover the conditional mean in the span of competing travel responses.

At the scale of each 8x8 cell, the observable record defines candidate
increments D. Learn the gain statistics D^T(x-anchor) from paired source
examples. The optimal update within this span solves a local Gram system.
The complementary image prior is learned jointly. Controls see the identical
features, all four inversion paths and response features from the sensor fit.
"""
import torch
from torch import nn
import torch.nn.functional as F
from restoration import Restore
from structure514 import objectives

MODES=('auto','timing','uncal','stack','mixing','latent','moment','misplaced','complement','direct')
def cell(x):
    return F.avg_pool2d(x,8,8)
def tile(x):
    return x.repeat_interleave(8,2).repeat_interleave(8,3)
def components(x):
    # Orthogonal detail spaces for each cell. No inter-cell boundary mixing.
    b=len(x)
    y=F.avg_pool2d(x,2,2)
    v=F.avg_pool2d(y,2,2)
    m=F.interpolate(y,scale_factor=2,mode='nearest')
    low=F.interpolate(v,scale_factor=4,mode='nearest')
    return torch.stack((x-m,m-low,low),1)
def stats(d):
    # d = [B,3 bands,3 response differences,H,W]
    a,b,c=d.unbind(2)
    aa,bb,cc,ab,bc,ac=cell(torch.cat((a*a,b*b,c*c,a*b,b*c,a*c),1)).chunk(6,1)
    scale=torch.stack((aa,bb,cc),2).add(1.0e-6).sqrt()
    return scale,(aa,bb,cc,ab,bc,ac)
def solve(gram,rhs,damping=.08):
    # Small symmetric system evaluated without batched solver synchronization.
    aa,bb,cc,ab,bc,ac=gram
    a,b,c=rhs.unbind(2)
    u=(1.+damping)*aa+.000001
    v=(1.+damping)*bb+.000001
    w=(1.+damping)*cc+.000001
    x=v*w-bc*bc
    y=ac*bc-ab*w
    z=ab*bc-ac*v
    den=(u*x+ab*y+ac*z).clamp_min(1.e-21)
    h=u*w-ac*ac
    g=ab*ac-u*bc
    f=u*v-ab*ab
    return torch.stack((x*a+y*b+z*c,y*a+h*b+g*c,z*a+g*b+f*c),2)/den[:,:,None]

def image(d,weight):
    w=tile(weight.flatten(1,2)).reshape_as(d)
    return (w*d).sum((1,2))

def target_moment(d,e):
    return cell((d*components(e[:,None])).flatten(1,2)).unflatten(1,(3,3))

def innovation(base,delta,pred,mode):
    d=components(delta)
    scale,gram=stats(d)
    # Residual and learned normalized moment in physical intensity units.
    b=cell(pred[:,3:12]).unflatten(1,(3,3))*.035
    if mode=='misplaced':b=b.roll((9,13),(-1,-2))
    if mode=='mixing':
        w=torch.cat((b/.035,b[:,:,:1]*0.),2).softmax(2)[:,:,:3]
    else:
        w=solve(gram,b*scale)
        w=3.*torch.tanh(w/3.)
    q=image(d,w)
    prior=.16*pred[:,0]
    if mode=='complement':
        # Damped subtraction avoids discontinuities at a change of rank.
        v=solve(gram,target_moment(d,prior))
        prior=prior-image(d,v)
    return base+q+prior,(d,scale,b)

class Fusion(nn.Module):
    def __init__(self,mode,width=48,depth=2):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.net=Restore(32,width,12,depth)
        a=torch.linspace(-1.,1.,256)
        u,v=torch.meshgrid(a,a,indexing='ij')
        self.register_buffer('coord',torch.stack([u,v,u*u+v*v,u*v])[None],persistent=False)

    def assemble(self,h,z):
        # Inputs ordered uncalibrated, timing, transfer, automatic, witnesses.
        assert h.size(1)==20 and z.size(1)==13
        j={'uncal':0,'timing':1}.get(self.mode,3)
        paths=h[:,:16].unflatten(1,(4,4))
        base=paths[:,j,2]
        first,early,seed,residual=paths.unbind(2)
        if self.mode in ('uncal','timing','auto'):
            paths=paths[:,j:j+1].expand(-1,4,-1,-1,-1)
            first,early,seed,residual=paths.unbind(2)
            witness=first*0.
            selected=z[:,:8]*0.
        else:
            witness=(h[:,16:20]-first[:,3:4])*10.
            selected=torch.cat([z[:,:4],z[:,8:12]],1)
        inp=torch.cat((seed*5.,(early-seed)*20.,(first-seed)*14.,residual*35.,witness,
                       self.coord.expand(len(h),-1,-1,-1),
                       selected[:,:,None,None].expand(-1,-1,256,256)),1)
        return inp.clamp(-8.,8.),base,seed[:,:3]-base[:,None]

    def reconstruct(self,x,target=None):
        h,aux=x
        design,z,d=self.assemble(h,aux)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda):
            u=self.net(design.contiguous(memory_format=torch.channels_last))
        reg=0.
        if self.mode in ('moment','latent','mixing','complement','misplaced','direct'):
            p,(parts,scale,m)=innovation(z,d,u,self.mode)
            if self.mode=='direct':p=z+.16*u[:,0]
            if target is not None and self.mode in ('moment','complement','misplaced','direct'):
                v=target_moment(parts,target-z)/scale
                if self.mode=='misplaced':m=m.roll((-9,-13),(-1,-2))
                # Target second moments are examples of counterfactual gains.
                # Ordinary least squares is proper for conditional means.
                reg=((m-v)/.035).square().mean()
        else:p=z+.16*u[:,0]
        return (p,u[:,1].clamp(-7.,5.),u[:,2].clamp(-7.,5.)),reg

    def forward(self,x):return self.reconstruct(x)[0]

    def loss(self,x,y,uncertainty=.018,coefficient=.12):
        out,reg=self.reconstruct(x,y)
        obj,rel,risk=objectives(out,y,uncertainty)
        return obj+coefficient*reg,rel,risk
