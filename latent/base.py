"""Common initial posterior mean for all matched neural fits."""
import numpy as np
import torch
from torch import nn
from evolve import dispersion, net, panel
from phase import spectrum


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("idx", torch.tensor(np.flatnonzero(panel.MASK)))
        for key, f, s in zip(("maps", "precision", "det"), dispersion._maps(), spectrum.maps()):
            a = np.concatenate((f[:4], s))
            if key == "maps":
                v = a[4:].reshape(8,75,2,100)
                v[:] = .45*v + .55*v.mean(2,keepdims=True)
            self.register_buffer(key, torch.tensor(a,dtype=torch.float32))

    def condition(self,x):
        z = x.flatten(2).index_select(2,self.idx).flatten(1)
        e = ((z@self.precision)*z[None]).sum(2).T/74.
        log = -.175*(self.det+74.*e.clamp_min(1.e-12).log())
        state = (z@self.maps).transpose(0,1).reshape(len(z),12,2,100)
        return z, e, log, state

    def forward(self,x):
        _,_,log,state = self.condition(x)
        return (log.softmax(1)[:,:,None,None]*state).sum(1)


class Control(Shared):
    def __init__(self,arm,mask):
        super().__init__()
        self.body = net.build(arm,mask)
        self.gain = nn.Parameter(torch.zeros(1))

    def forward(self,x):
        return super().forward(x)+self.gain*self.body(x)


def loss(pred,target):
    # Same supervision and motion loss for all networks. Scale each target
    # by its own change energy with a floor for nearly steady examples.
    y = pred[:,:2]
    diff = y-target
    a = y[:,1]-y[:,0]
    b = target[:,1]-target[:,0]
    field = (diff.square().mean((1,2))+1.e-5).sqrt()
    scale = (b.square().mean(1)+.025).sqrt()
    motion = ((a-b).square().mean(1)+1.e-5).sqrt()
    sim = (a*b).mean(1)/((a.square().mean(1)+.025).sqrt()*scale)
    return (field + .28*motion/scale + .06*(1.-sim)).mean()
