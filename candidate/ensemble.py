"""Conditional hidden field and increment ensembles for the fixed 75-value task.

The common Trace point estimate is augmented by four antithetic pairs of
learned spatial directions. Each direction has separate midpoint and signed
velocity fields. The energy score is evaluated on samples, without drawing
random numbers or performing any per-query optimization.
"""
import numpy as np
import torch
from torch import nn

from evolve import panel
from latent import base, common

ARMS = ("Branch", "NoProbe", "Point")


def _join(mid, change):
    return torch.stack((mid-.5*change, mid+.5*change), dim=-2)


def energy(paths, weights, target):
    """Exact finite-mixture energy score with Euclidean RMS distances."""
    samples = paths.flatten(2)
    obs = target.flatten(1)
    scale = samples.size(-1)**-.5
    residual = torch.linalg.vector_norm(samples-obs[:, None], dim=-1)
    pair = torch.linalg.vector_norm(samples[:, :, None]-samples[:, None], dim=-1)
    return scale*((weights*residual).sum(1)
                  -.5*(weights[:, :, None]*weights[:, None]*pair).sum((1, 2)))


class Ensemble(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.trace = common.Observer("Observer").requires_grad_(False)
        # Antisymmetrizing the local features keeps the response odd under a
        # sign flip while preserving the posterior standard deviations.
        self.spatial = nn.Sequential(
            nn.Conv2d(10, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1), nn.SiLU())
        self.update = nn.Conv2d(16, 2, 1, bias=False)
        self.mode = nn.Conv2d(16, 8, 1, bias=False)
        self.gate = nn.Sequential(nn.Linear(16+4, 24), nn.SiLU(), nn.Linear(24, 8))
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        if arm == "Point":
            self.mode.requires_grad_(False)
            self.gate.requires_grad_(False)
        # Harmonic-like normalized radial weights preserve spatial information
        # in the signed discrepancy of two held-out exterior frames.
        xy = np.argwhere(panel.MASK)
        dst = np.indices((10, 10)).reshape(2, -1).T+5
        d2 = ((xy[:, None]-dst)**2).sum(2)
        lift = 1./(.25+d2)
        self.register_buffer("lift", torch.tensor(lift/lift.sum(0), dtype=torch.float32))

    @torch.no_grad()
    def features(self, x):
        prior, variance = self.trace.estimate(x)
        z = x.flatten(2).index_select(2,self.trace.idx).flatten(1).double()
        shift = z.mean(1, keepdim=True)
        z = z-shift
        level = z.square().mean(1, keepdim=True)
        guess = (z[:, :45]@self.trace.probe).transpose(0,1)
        error = z[:, None, 45:]-guess
        risk = error.square().mean(2)
        e = (((z@self.trace.prec)*z[None]).sum(2).T/74).clamp_min(1.e-15)
        evidence = -.19*(self.trace.det+74*e.log())
        log_risk = (risk+.02*level+1.e-15).log()
        w = (evidence-3.*log_risk).softmax(1)
        # Full-history likelihood alone combines the probe predictions.
        # These are reliability features measured on observed values.
        residual = (evidence.softmax(1)[:, :, None]*error).sum(1).view(-1,2,15)
        if self.arm == "NoProbe":
            residual = torch.zeros_like(residual)
        history = z.reshape(-1,5,15)
        motion = history[:,1:]-history[:,:4]
        v = self.trace.var
        dv = (v[:, :100]+v[:, 100:]-2*self.trace.lag).clamp_min(0.)
        sd = ((w*e)@dv).clamp_min(0.).sqrt().float()
        prior_d = prior[:,1]-prior[:,0]
        prior_m = prior.mean(1)-shift.float()
        signed = torch.cat((history[:, -1:], motion[:, -3:], residual),1).float()@self.lift
        signed = torch.cat((signed,prior_m[:,None],prior_d[:,None]),1)
        spread = variance.mean(1).clamp_min(0.).sqrt()
        absolute = torch.stack((spread,sd),1)
        summary = torch.stack((residual.square().mean((1,2)), motion.square().mean((1,2)),
                               (residual[:,1]-residual[:,0]).square().mean(1),
                               (w*w).sum(1)),1).float()
        return prior, signed, absolute, summary

    def distribution(self, x):
        prior, signed, absolute, summary = self.features(x)
        b = x.shape[0]
        both = torch.cat((torch.cat((signed,absolute),1),
                          torch.cat((-signed,absolute),1)),0)
        pos, neg = self.spatial(both.asinh().view(2*b,10,10,10)).chunk(2)
        odd = .5*(pos-neg)
        # Soft limits in units of conditional uncertainty. Retain a small
        # response channel when within-law covariances are nearly singular.
        units = absolute.clamp(.025,2.)
        correction = self.update(odd).flatten(2).tanh()*units*.25
        center = prior+_join(correction[:,0], correction[:,1])
        if self.arm == "Point":
            return center[:,None], center.new_ones((b,1))
        spatial = self.mode(odd).view(b,4,2,100)
        norm = (spatial.square().mean(3,keepdim=True)+1.e-5).sqrt()
        branch = .75*units[:,None]*(spatial/norm).tanh()
        mode = _join(branch[:,:,0],branch[:,:,1])
        features = torch.cat((.5*(pos+neg).mean((2,3)),summary.asinh()),1)
        weights = (2.*self.gate(features).tanh()).softmax(1)
        return center[:,None]+torch.cat((mode,-mode),1), weights

    def forward(self, x):
        paths, weights = self.distribution(x)
        return (weights[:,:,None,None]*paths).sum(1)


def build(arm, mask):
    if arm not in ARMS or not np.array_equal(np.asarray(mask), panel.MASK):
        raise ValueError("expected a known ensemble arm and the exterior ring")
    return Ensemble(arm)


def loss(model, x, y):
    paths, weights = model.distribution(x)
    mean = (weights[:,:,None,None]*paths).sum(1)
    field = energy(paths,weights,y)
    change = energy(paths[:,:,1]-paths[:,:,0],weights,y[:,1]-y[:,0])
    return base.loss(mean,y)+.25*(field+.5*change).mean()
