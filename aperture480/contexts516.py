"""Larger inference context for the released PA OmniNet architecture.

OADAT's own split, reference and signal-derived normalization are fixed.
Map the resulting shared range [-.2,1] to [0,1] before the 3-channel net.
"""
import torch
from torch.nn import functional as F
from torch import nn
from restoration import Image

class Omni(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=Image('omni').net
        u=torch.arange(-5,6).float()/1.5
        a=torch.softmax(-u.square()/2,dim=0)
        self.register_buffer('filt',(a[:,None]*a[None]).view(1,1,11,11),persistent=False)
    def forward(self,x,ctx):
        z,w=ctx
        to3=lambda v:((v[:,:,None]+.2)/1.2).expand(-1,-1,3,-1,-1)
        v=((x+.2)/1.2).expand(-1,3,-1,-1)
        return self.core(to3(z),to3(w),v).float()
    def compare(self,z,y):
        # A local Gaussian-window SSIM plus MSE fit, unit dynamic range.
        y=((y[:,None]+.2)/1.2).expand_as(z)
        a=torch.cat((z,y,z.square(),y.square(),z*y),1)
        # TF32 cancellation in local second moments can otherwise dominate
        # errors on nearly constant foreground and empty regions.
        with torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
            g=F.conv2d(F.pad(a,(5,)*4,mode='reflect'),self.filt.expand(15,1,-1,-1),groups=15)
        x0,y0,xx,yy,xy=g.chunk(5,dim=1)
        s=(2*x0*y0+.0001)*(2*(xy-x0*y0)+.0009)
        d=(x0.square()+y0.square()+.0001)*((xx-x0.square()).clamp_min(0.)+(yy-y0.square()).clamp_min(0.)+.0009)
        return .84*(1.-(s/d).mean())+.16*(z-y).square().mean()

def ctx16(task,x,y,b):
    j=16 if task[0]=='s'else 0
    return tuple(v[j:j+16].unsqueeze(0).expand(b,-1,-1,-1)for v in (x,y))

def patch(p):
    return p.mean(1)*1.2-.2
