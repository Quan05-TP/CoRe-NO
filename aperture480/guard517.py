"""Source-only spectral shape diagnostics and cross-fitted controller training.

The normalized magnitude spectrum of each channel is invariant to a pure
delay and a channelwise scalar gain. Its shape can veto a poor hypothesis.
A more flexible version can also estimate dispersive log-amplitude changes.
No ground-truth waveforms, injection settings or case IDs at prediction time.
"""
import torch
from torch.nn import functional as F
import math
from closure import frame
from reliability import transform
from profile_calibration import decision,apply

def spectrum(y):
    p=y.abs().square()
    norm=p.mean(-1,keepdim=True).clamp_min(1.e-12)
    return ((p/norm)+.00001).log()*.5

class Shape:
    def __init__(self,src):
        z=spectrum(src)
        m=z.mean(1)
        self.mu=m.mean(0)
        diff=m-self.mu
        cov=diff.double().T@diff.double()/len(diff)
        cov.diagonal().add_(.0025)
        self.W=torch.cholesky_inverse(torch.linalg.cholesky(cov)).float()
        # Estimate spectral templates *only* from training observations.
        self.ind=z.mean(0)
        self.low=frame(z.shape[-1],z.device)[1:21]
        self.base=self.value(src)
        self.q=self.base.quantile(self.base.new_tensor([.5,.9,.95,.99,.995,.999]))
    def value(self,y):
        z=spectrum(y).mean(1)-self.mu
        return ((z@self.W)*z).sum(1)
    def filter(self,y):
        # Estimate a low-quefrency causal transfer direction from the
        # ensemble of sensors. No knowledge of number or timing of echoes.
        z=spectrum(y)
        d=z-self.ind
        a=d@self.low.T
        center=a.median(1).values
        spread=(a-center[:,None]).abs().median(1).values
        q=(center.abs()/(.23*spread+.004)).clamp(0.,12.)
        # Smooth the consensus, shrink local fluctuations.
        b=center*.80*q.square()/(q.square()+2.)
        log=(b@self.low).clamp(-.55,.55)
        # A real, even transfer amplitude defines a minimum-phase
        # approximation via causal cepstral projection.
        c=torch.fft.irfft(log,n=2*(log.shape[-1]-1))
        h=log.shape[-1]-1
        c[:,1:h]*=2.
        c[:,h+1:]=0.
        f=torch.fft.rfft(c)
        f=f-f[:,:1].real
        return y*(.8*(-f).exp()+.2)[:,None],q

def scores(cost):
    # Rank against scores relative to the energy of the best correction.
    a=cost.amin(1,keepdim=True)
    denom=a.clamp_min(1.)
    rel=(cost-a)/denom
    return torch.cat((cost.clamp_min(1.).log(),rel.clamp(0.,40.).log1p()),1)

def scaled_weight(est,cost,amount=2.5,penalty=50.):
    m=cost.new_tensor([0.,7.,23.,63.])
    n=cost.amin(1,keepdim=True).clamp_min(1.)
    delta=(cost-n)/n
    return (-(delta*4096.+penalty*m)*amount*.01).softmax(1)

def avg(y,est,w):
    par=(est*w[:,:,None,None]).sum(1)
    return transform(y,*(-par).unbind(2))

def feature(y,model,est,cost):
    z=avg(y,est,scaled_weight(est,cost))
    dr=(y-z).abs().square().mean((1,2)).sqrt()
    p=y.abs().square().mean((1,2)).sqrt().clamp_min(.0001)
    d=est[:,:,:,0]
    g=est[:,:,:,1]
    a=scores(cost)
    def summary(u):
        a=u.mean(2)
        p=u.square().mean(2).sqrt()
        f=(u-u.roll(1,2)).square().mean(2).sqrt()
        b=(u-2*u.roll(1,2)+u.roll(2,2)).square().mean(2).sqrt()
        return torch.cat([a,p,f,b,u.abs().amax(2)],1)
    u=model.value(y)
    return torch.cat((a,summary(d),summary(g),p[:,None].log(),(dr/p)[:,None],
                      (u/model.q[3])[:,None]),1)
