"""Conditional latent state, prequential trace checks and velocity reliability.

Each latent hypothesis comprises a two-lead midpoint and a signed velocity
with conditional covariance. The learned correction only changes likelihoods
and the gain on each of these components. The model cannot synthesize a free
response field. All calculations retain sample independence.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from evolve import dispersion, panel
from phase import spectrum
from .base import Shared


@lru_cache(None)
def maps():
    xy = np.argwhere(panel.MASK)
    patch = np.indices((10,10)).reshape(2,-1).T+5
    src = np.column_stack((np.tile(xy,(5,1)),np.repeat(np.arange(-4,1),15)))
    dst = np.column_stack((np.tile(patch,(2,1)),np.repeat([1,2],100)))
    tests, covariances = [], []
    for j, law in enumerate(list(dispersion.LAWS[:4])+spectrum._laws()):
        cov = dispersion._cov if j < 4 else spectrum._cov
        k = cov(src,src,law)+np.eye(75)*law[-1]
        def condition(n, query):
            ki = np.linalg.inv(k[:n,:n])
            u = ki.sum(0)
            cross = cov(src[:n],query,law)
            weights = ki@cross + np.outer(u,(1.-u@cross)/u.sum())
            return weights
        # Predict frames four and five separately, using the strict prefix.
        checks = np.zeros((75,30))
        for i,n in enumerate((45,60)):
            checks[:n,15*i:15*(i+1)] = condition(n,src[n:n+15])
        tests.append(checks)
        w = condition(75,dst)
        c = cov(src,dst,law)
        u = np.linalg.inv(k).sum(0)
        diag = 1.-(w*c).sum(0)+(1.-u@c)/u.sum()
        # Ordinary kriging error covariance with an unknown constant offset.
        off = cov(dst[:100],dst[100:],law).diagonal()-(w[:,:100]*c[:,100:]).sum(0)
        off += (1.-u@c[:,:100])/u.sum()
        level = (diag[:100]+diag[100:]+2*off)/4.
        speed = diag[:100]+diag[100:]-2*off
        covariances.append(np.stack([level,speed]).clip(1.e-7))
    return np.array(tests), np.array(covariances)


class Filter(Shared):
    def __init__(self,arm):
        super().__init__()
        if arm not in ("Filter","NoTrace","NoRisk","NoSign","Mixer"):
            raise ValueError(arm)
        self.arm = arm
        for name, val in zip(("checks","cov"),maps()):
            self.register_buffer(name,torch.tensor(val,dtype=torch.float32))
        self.encoder = nn.Sequential(nn.Conv1d(13,32,1),nn.SiLU(),
                                     nn.Conv1d(32,24,1),nn.SiLU(),nn.Conv1d(24,3,1))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def estimate(self,x):
        z, energy, logits, state = self.condition(x)
        mean = state.mean(2)
        vel = state[:,:,1]-state[:,:,0]
        p = logits.softmax(1).unsqueeze(2)
        center = (p*mean).sum(1,keepdim=True)
        drift = (p*vel).sum(1,keepdim=True)
        spread = self.cov[None]*energy.clamp_min(1.e-7)[:,:,None,None]
        level_var, motion_var = spread.unbind(2)
        prefix = (z@self.checks).transpose(0,1)
        target = z[:,None,45:]
        previous = z[:,None,30:60]
        forecast = prefix-previous
        truth = target-previous
        err = (prefix-target).square().mean(2,keepdim=True)
        persistence = truth.square().mean(2,keepdim=True)
        rel = ((err+.001)/(persistence+.001)).log()
        cosine = (forecast*truth).mean(2,keepdim=True)/(
            (forecast.square().mean(2,keepdim=True)+.001)*(persistence+.001)).sqrt()
        trace = float(self.arm not in ("NoTrace","Mixer"))
        risk = float(self.arm not in ("NoRisk","Mixer"))
        signed = float(self.arm not in ("NoSign","Mixer"))
        def local(a):
            return a.expand_as(mean)
        features = [local(p),local(energy[:,:,None].clamp_min(1.e-6).log()),
                    local(trace*rel),local(trace*cosine),local(trace*err.log1p()),
                    risk*level_var,risk*motion_var,mean.square(),vel.square(),
                    (mean-center).square(),signed*mean*vel,signed*drift*vel,
                    signed*(mean-center)*vel]
        feat = torch.stack(features,2).asinh().reshape(-1,13,100)
        mix, level, speed = self.encoder(feat).view(len(z),12,3,100).tanh().unbind(2)
        if self.arm == "Mixer":
            speed, level = 0.*speed, 0.*level
        # The bounded velocity gain can reverse sign. State feedback is
        # shrinkage towards the mixture center, preserving constant shifts.
        post = (logits[:,:,None]+2.5*mix).softmax(1)
        adjusted = mean+.45*level*(mean-center)
        updated = (1.+1.25*speed)*vel
        paths = torch.stack((adjusted-.5*updated,adjusted+.5*updated),2)
        pred = (post[:,:,None]*paths).sum(1)
        # Approximate marginal posterior. Does not assume calibration.
        noise = level_var + .25*motion_var
        var = (post[:,:,None]*(noise[:,:,None]+(paths-pred[:,None]).square())).sum(1)
        return pred,var.clamp_min(1.e-7)

    def forward(self,x):
        return self.estimate(x)[0]
