"""Same local gain test on the independent sparse BP task.

Candidate fields are global, local and local plus coarse spectral estimates.
All three use source-only coefficients shared with a direct concatenation
control. This always predicts a dense backprojection, never pressure.
"""
import torch
from torch import nn
from torch.nn import functional as F
from restoration import Restore
from contrasts522 import innovation,target_moment

MODES=('deep','stack','latent','moment','direct','local','average','misplaced','complement')

class Translation(nn.Module):
    def __init__(self,mode,width=64,depth=3):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.core=Restore(8,width,12,depth)
        q=torch.linspace(-1.,1.,256)
        x,y=torch.meshgrid(q,q,indexing='ij')
        self.register_buffer('coords',torch.stack((x,y,x*x+y*y,x*y))[None],persistent=False)

    def forward(self,x,candidate,target=None):
        a,b,c=candidate.unbind(1)
        coord=self.coords.expand(len(x),-1,-1,-1)
        z=b
        # Extra channels expose the same correlated predictor paths even
        # when a different inductive bias is used for their combination.
        delta=torch.stack([x-b,a-b,c-b],1)
        t=torch.cat((b[:,None]*5.,delta*8.,coord),1)
        if self.mode=='deep':
            t=torch.cat((x[:,None]*5.,torch.zeros_like(delta),coord),1)
            z=x
        if self.mode=='local':
            t=torch.cat((z[:,None]*5.,torch.zeros_like(delta),coord),1)
        if self.mode=='average':z=(x+a+b+c)*.25
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
            u=self.core(t.clamp(-8.,8.).contiguous(memory_format=torch.channels_last))
        aux=0.
        if self.mode in ('moment','latent','misplaced','complement','direct'):
            pred,(parts,scale,m)=innovation(z,delta,u,self.mode)
            if self.mode=='direct':pred=z+.16*u[:,0]
            if target is not None and self.mode!='latent':
                v=target_moment(parts,target-z)/scale
                if self.mode=='misplaced':m=m.roll((-9,-13),(-1,-2))
                aux=((m-v)/.035).square().mean()
        else:pred=z+.16*u[:,0]
        return pred,u[:,1:3].clamp(-7.,5.),aux

def loss(net,x,c,target,coef=.008,risk=.00075):
    y,q,aux=net(x,c,target)
    e=y-target
    rmse=e.square().mean((1,2)).clamp_min(1.e-14).sqrt().mean()
    intensity=e.detach().abs()
    dx=(e.detach().diff(dim=1)[:,:,:-1])
    dy=(e.detach().diff(dim=2)[:,:-1,:])
    gradient=F.pad((.5*(dx.square()+dy.square())+1.e-12).sqrt(),(0,1,0,1))
    mag=torch.stack((intensity,gradient),1)
    err=((mag+.00004)*100.*(-q).exp()+q).mean()
    return rmse+coef*aux+risk*err,rmse,err
