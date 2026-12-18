"""Neural corrections sharing the 44-law likelihood and initial forecast."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from evolve import net, panel
from . import fit, bank

NAMES = ("Observer","FrozenGain","WithoutTraceFeatures","WithoutRiskFeatures","WeightOnly")
CONTROLS = tuple("Same"+k for k in net.ARMS)


class Observer(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm = arm
        self.register_buffer("idx", torch.tensor(np.flatnonzero(panel.MASK)))
        items = bank._bank(tuple(np.argwhere(panel.MASK).ravel()))
        for name,v in zip(("maps","prec","det","var","lag","probe"),items):
            self.register_buffer(name,torch.tensor(v,dtype=torch.float64))
        if arm in CONTROLS:
            self.body = net.build(arm[4:],panel.MASK)
            self.gain = nn.Parameter(torch.zeros(1))
        elif arm in NAMES:
            self.f = nn.Sequential(nn.Linear(12,48),nn.SiLU(),nn.Linear(48,32),
                                   nn.SiLU(),nn.Linear(32,3))
            nn.init.zeros_(self.f[-1].weight)
            nn.init.zeros_(self.f[-1].bias)
        else:
            raise ValueError(arm)

    def estimate(self,x):
        z = x.flatten(2).index_select(2,self.idx).flatten(1).double()
        shift = z.mean(1,keepdim=True)
        z = z-shift
        e = (((z@self.prec)*z[None]).sum(2).T/74).clamp_min(1.e-15)
        level = z.square().mean(1,keepdim=True)
        guess = (z[:,:45]@self.probe).transpose(0,1)
        risk = (guess-z[:,None,45:]).square().mean(2)
        log_risk = (risk+.02*level+1.e-15).log()
        log = -.19*(self.det+74*e.log())-3.*log_risk
        paths = (z@self.maps).transpose(0,1).reshape(len(x),-1,2,100)
        delta = paths[:,:,1]-paths[:,:,0]
        w = log.softmax(1)
        drift = (w[:,:,None]*delta).sum(1,keepdim=True)
        err = (delta-drift).square().mean(2)
        contrast = (z[:,15:]-z[:,:60]).square().mean(1,keepdim=True)
        fast = ((contrast/(level+1.e-15)-.5)/.65).clamp(0,1)
        if self.arm in NAMES:
            obs = z[:,None,60:]-z[:,None,45:60]
            signal = guess[:,:,15:]-guess[:,:,:15]
            sim = (signal*obs).mean(2)/((signal.square().mean(2)+1.e-5)*(obs.square().mean(2)+1.e-5)).sqrt()
            trace = float(self.arm!="WithoutTraceFeatures")
            conf = float(self.arm!="WithoutRiskFeatures")
            motion = self.var[:,:100]+self.var[:,100:]-2*self.lag
            evidence = [w, e.log(), fast.expand_as(w), trace*sim, trace*log_risk,
                        conf*err, conf*e*motion.mean(1), conf*e*self.var.mean(1),
                        (delta*drift).mean(2), delta.square().mean(2),
                        paths.mean(2).square().mean(2), (paths.mean(2)*delta).mean(2)]
            adj, acc, strength = self.f(torch.stack(evidence,2).float().asinh()).tanh().double().unbind(2)
            if self.arm=="FrozenGain":
                adj = 0.*adj
            if self.arm=="WeightOnly":
                acc, strength = 0.*acc, 0.*strength
            w = (log+2.*adj).softmax(1)
            paths = paths.mean(2,keepdim=True)*(1.+.12*strength[:,:,None,None]) + (
                paths-paths.mean(2,keepdim=True))*(1.+.8*acc[:,:,None,None])
        avg = (w[:,:,None,None]*paths).sum(1)
        vel = avg[:,1]-avg[:,0]
        ambiguity = (w*(delta-vel[:,None]).square().mean(2)).sum(1,keepdim=True)
        power = vel.square().mean(1,keepdim=True)
        alpha = power/(power+.42*ambiguity+1.e-15)*(.52+.48*fast)
        center = avg.mean(1)
        center = center-.18*(1.-fast)*(center-center.mean(1,keepdim=True))
        y = torch.stack((center-.5*alpha*vel,center+.5*alpha*vel),1)
        variance = ((w*e*(74./72.))@self.var).reshape_as(y)
        variance = variance + (w[:,:,None,None]*(paths-y[:,None]).square()).sum(1)
        pred = (y+shift[:,:,None]).float()
        if self.arm in CONTROLS:
            pred = pred+self.gain*self.body(x)
        return pred,variance.float()

    def forward(self,x):
        return self.estimate(x)[0]


def build(arm,mask):
    return Observer(arm)


def train(public,root,slot):
    fit.net = type("Arms",(),dict(ARMS=CONTROLS,__file__=__file__))
    fit.ARMS = CONTROLS+NAMES
    fit.EXTRA = NAMES
    fit.build = build
    fit.train(public,root,slot,"control")
    fit.train(public,root,slot,"state")


if __name__=="__main__":
    train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
