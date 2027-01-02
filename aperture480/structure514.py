"""Image-space mechanism tests for sparse acoustic histories.

Every control has the same shape for the trainable core and sees a fixed
calibration transform. The data-driven scale estimate is trained on the
detached reconstruction's residuals. The pressure target is never an input.
"""
import torch
from torch import nn
from torch.nn import functional as F
from restoration import Restore

PLAIN=('untouched','free','profile')
ARMS=PLAIN+('multifit','spread','shift','aligned','gate')

def input_keys(arm):
    if arm in PLAIN:return [arm]
    if arm=='multifit':return ['profile','common']
    if arm in ARMS:return ['profile','common','risks']
    raise KeyError(arm)

def decomposition(t):
    # Three levels of an orthogonal scale decomposition on square cells.
    second=F.avg_pool2d(t,2,2)
    fourth=F.avg_pool2d(second,2,2)
    up=lambda x,k:F.interpolate(x,scale_factor=k,mode='nearest')
    return torch.cat((t-up(second,2),up(second-up(fourth,2),2),up(fourth,4)),1)

class Structure(nn.Module):
    def __init__(self,arm,width=48,depth=2):
        super().__init__()
        self.arm=arm
        self.net=Restore(20,width,6,depth)
        i=torch.linspace(-1.,1.,256)
        a,b=torch.meshgrid(i,i,indexing='ij')
        self.register_buffer('coord',torch.stack([a,b,a*a+b*b,a*b])[None],persistent=False)

    def design(self,x):
        first,early,seed,residual=x[:,:4].unbind(1)
        z=seed[:,None]
        core=torch.stack((seed*5.,(early-seed)*20.,(first-seed)*14.,
                          residual*35.,early*5.),1)
        extra=x.new_zeros(len(x),5,256,256)
        risk=x.new_zeros(len(x),6,256,256)
        if x.shape[1]>4:
            extra=torch.cat([(x[:,4:8]-first[:,None])*8.,x[:,8:9]*12.],1)
        if x.shape[1]>9:
            r=x[:,9:15].clamp_min(0.)
            if self.arm=='shift':r=r.roll((71,109),(-2,-1))
            if self.arm=='spread':
                r=r[:,[0,0,0,3,3,3]]
            risk=(r*125.).log1p()
        t=torch.cat([core,self.coord.expand(len(x),-1,-1,-1),extra,risk],1)
        return z,t.clamp(-8.,8.),risk

    def forward(self,x):
        z,t,risk=self.design(x)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.net(t.contiguous(memory_format=torch.channels_last))
        # The input seed is the default reconstruction at initialization.
        r,logsize,logedge,*_=a.unbind(1)
        delta=.16*r[:,None]
        if self.arm=='gate':
            penalty=risk[:,[1,2,0]]+.75*risk[:,[4,5,3]]
            # At fixed logits a larger ambiguity lowers the coefficient of
            # the observed contrast, allowing a larger image prior update.
            trust=(a[:,3:]+.25-penalty).sigmoid()
            alt=decomposition(delta)
            delta=(alt*(1.35-trust)).sum(1,keepdim=True)
        pred=z[:,0]+delta[:,0]
        return pred,logsize.clamp(-7.,5.),logedge.clamp(-7.,5.)

def edge(x):
    a=x[:,1:,:-1]-x[:,:-1,:-1]
    b=x[:,:-1,1:]-x[:,:-1,:-1]
    return (.5*(a.square()+b.square())+1.e-12).sqrt()

def objectives(triple,target,uncertainty=.018):
    p,r,g=triple
    e=p-target
    rms=e.square().mean((1,2)).clamp_min(1.e-14).sqrt()
    rel=rms/target.square().mean((1,2)).sqrt().clamp_min(.01)
    def risk(t,log):
        # Conditional Laplace scale. Bounded logits, shared channel width.
        return ((t+.00004)*100.*(-log).exp()+log).mean()
    err=e.detach()
    rr=risk(err.abs(),r)+risk(edge(err),g[:,:-1,:-1])
    return rel.mean()+uncertainty*rr,rel.mean(),rr
