"""Exterior-conditioned conditional means of signed spatiotemporal contrasts.

An atom is a law for increments of a field, not a system identifier. Fit all
atoms on the actual 75-sample geometry. No interior observations enter model
selection or normalization at inference. See METHODS.md for missing sites.
"""
import math
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .frames import geometry, dct, bands
from .geometry import CORE
from .source import CATALOG
from .operator import Reach, dense

NAMES = ("Path", "NoLaws", "NoUpdate", "NoEvidence", "PathFlat", "NoDelay",
         "PathEnergy", "PathDirect", "PathPrior", "SharedBand", "PathNoProbe")
COUNT = 32


def laws(xyz, suppress_delay=False):
    from scipy.special import j0
    dx, dy, dt = (xyz[:, None] - xyz[None]).transpose(2, 0, 1)
    r = np.hypot(dx, dy)
    # Positive definite by isotropic spectral measure and a finite radial
    # mixture with symmetric temporal frequencies. Random phases are latent.
    out = []
    for k in (.16, .31, .6, 1.1, 1.94):
        for width in (.14, .63):
            freq = 1. + width*np.array([-.95, -.51, -.02, .44, .91])
            space = j0(freq[:, None, None]*k*r)
            for w in (.37, 1.22):
                omega = 0.*freq+1. if suppress_delay else freq
                out.append((space*np.cos(omega[:, None, None]*w*dt)).mean(0))
    for l in (1.3, 3.3, 7., 15.):
        for a in (.19, .85, 2.45):
            # Advected Gaussian filament with an unresolved isotropic drift.
            # Average the cross spectrum over a Gaussian velocity distribution.
            rate = 0. if suppress_delay else a
            s = 1.+(rate*dt)**2
            out.append(np.exp(-.5*(r/l)**2/s - (.27*a*dt)**2)/s +
                       .08*np.exp(-.5*(r/(l*.32))**2 - (a*dt)**2))
    assert len(out)==COUNT
    return np.stack(out)


def compile_laws(view, suppress_delay=False, return_checks=False):
    target = [(x+.5,y+.5,t) for t in (-1, 0, 1, 2) for x,y in CORE]
    k = laws(np.vstack([view, target]), suppress_delay)
    eye = np.eye(75)[None]
    v = k[:, :75, :75] + .007*eye
    p = np.linalg.inv(v)
    s = p.sum(1, keepdims=True)
    z = s.sum(2, keepdims=True)
    p = p - s.transpose(0, 2, 1) @ s / z
    h, logdet = np.linalg.slogdet(v)
    assert (h == 1).all() and z.min()>0.
    logdet = logdet + np.log(z.flatten()/75.)
    contrast = np.diff(np.eye(64).reshape(4, 16, 64), axis=0).reshape(48, 64)
    cross = k[:, :75, 75:] @ contrast.T
    estimate = p @ cross
    error = contrast @ k[:, 75:, 75:] @ contrast.T - cross.transpose(0, 2, 1) @ estimate
    q = dct().astype(float)
    var = np.stack([np.diagonal(q.T@error[:, i:i+16, i:i+16]@q, axis1=1, axis2=2)
                    for i in (0,16,32)], axis=1)
    assert var.min() > -1.e-5
    var = np.stack([var[...,0], var[...,1:3].sum(-1), var[...,3:].sum(-1)], -1)/16.
    # A true block omission of the entire history of each spatial site.
    t = len(np.unique(view[:, 2]))
    indexes = np.arange(75).reshape(t, -1).T
    blocks = p[:, indexes[:, :, None], indexes[:, None, :]]
    inverse = np.linalg.inv(blocks)
    stencil = inverse[:, :, -1]-inverse[:, :, -2]
    probe = np.einsum('bnt,bntc->bcn',stencil,p[:, indexes])
    variance = stencil[..., -1]-stencil[..., -2]
    assert np.min(variance)>0.
    if return_checks:
        return estimate, probe, variance, indexes, p, var, k
    m = np.zeros((COUNT, 75, 25))
    m[:, :, :len(indexes)] = probe/np.sqrt(variance[:,None])
    normalizer = np.log(variance).mean(1)
    # Restrict to distinct sufficient statistics for quadratic energy.
    tri = np.tril_indices(75)
    pe = p[:, tri[0], tri[1]]*(1.+(tri[0]!=tri[1]))
    coeff = np.concatenate((estimate, m), -1)
    stats = np.column_stack((logdet,normalizer,var.reshape(COUNT,-1)))
    return coeff.astype('f'), pe.astype('f'), stats.astype('f')


@lru_cache(maxsize=2)
def all_laws(no_delay):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        cache = {}
        ids = []
        records = []
        for lay, action in CATALOG:
            v = lay.view(action)
            key = v.tobytes()
            if key not in cache:
                cache[key] = len(records)
                records.append(compile_laws(v, no_delay))
            ids.append(cache[key])
    # One contiguous bank in uploaded order. Always use actual coordinates.
    return np.asarray(ids), *(np.stack(v) for v in zip(*records))


class Evidence(nn.Module):
    def __init__(self, no_delay=False):
        super().__init__()
        for k,v in zip(("ids", "coef", "prec", "stats"), all_laws(no_delay)):
            self.register_buffer(k, torch.from_numpy(v), persistent=False)
        self.register_buffer("tri",torch.tril_indices(75,75), persistent=False)

    def forward(self, z, m, code, t, order, no_probe=False, blind=False):
        ix = self.ids.index_select(0, code)
        pos = order.index_select(0, code).flatten(1)
        raw = z[:, :5].flatten(1)
        # Absent slots all map to the extra scratch column.
        inp = raw.new_zeros(len(z),76).scatter_add_(1,pos,raw)[:, :75]
        stat = self.stats.index_select(0,ix)
        prod = inp.index_select(1,self.tri[0])*inp.index_select(1,self.tri[1])
        energy = (self.prec.index_select(0,ix) @ prod.unsqueeze(2)).squeeze(2)
        energy = (energy / 74.).clamp_min(1.e-6)
        n = m[:, -1].sum(1,True)
        rate = (4.*t[:, 3:4]).exp()/(1.+t[:,1:2])
        y = torch.matmul(inp[:,None,None],self.coef.index_select(0,ix)).squeeze(2)
        pred = y[:, :, :48].view(len(z),COUNT,3,16)/rate[:,:,None,None]
        rv = (y[:,:,48:].square()/energy[...,None]).clamp_max(30.).sum(2)/n.clamp_min(1.)
        logv = energy.log()
        # TV across the observed field is scale-free. A log marginal removes
        # the unobserved common offset and integrates the unknown amplitude.
        fit = -.5*(stat[:,:,0]/74.+logv)
        critic = -.5*(stat[:,:,1]+logv+rv)
        if no_probe:critic=critic*0.
        postvar = stat[:,:,2:].view(len(z),COUNT,3,3)*(
            energy/rate.square())[:,:,None,None]
        q = postvar.clamp_min(1.e-7).log()
        scores = torch.stack((fit,critic),2)
        if blind:
            scores=scores*0.
            q=q*0.
        complete = m.sum((1,2)) == 75
        return pred.clamp(-20.,20.),scores,q,complete


class Path(Reach):
    def __init__(self, variant='Path', d=192):
        super().__init__("SingleHead", d)
        self.kind = "EnergyOnly" if variant=="PathEnergy" else "SingleHead"
        self.variant = variant
        self.evidence = Evidence(variant=="NoDelay")
        self.context = dense(2*d+4,192,9*COUNT+9)
        self.correct = nn.Sequential(nn.Linear(20,48),nn.SiLU(),nn.Linear(48,9))
        self.assess = dense(2*d+18+18,160,27)
        del self.error

    def estimate(self, packet, valid=None):
        k=self.variant
        p=self.public
        z,m,code,t,scale=p(packet,valid)
        v,meta,edge,line=p.orient(z,m,code,t)
        x=self.raw(torch.cat((v,edge),-1))
        a=self.line(line)
        prod=a.square().log1p() if self.kind=="EnergyOnly" else (x*a).asinh()
        h=self.state(torch.cat([x.square().log1p(),prod,meta],-1))
        u,c=self.first(x,h,self.kind)
        w,e=self.second(u,c,self.kind)
        r=self.free(w)+self.local(a*(1.+e.tanh()))
        charts=p.undo(r.view(len(z),8,3,16))
        alpha=p.undo(self.score(e).view_as(charts))
        direct=(alpha.softmax(1)*charts).sum(1)
        pred, scores, q, exact=self.evidence(z,m,code,t,p.order,k=="PathNoProbe",k=="NoEvidence")
        band=bands(pred,p.unit).log1p()
        pooled=torch.cat([e.mean(1),e.square().mean(1).log1p()],-1)
        path=self.context(torch.cat([pooled,t],1)).view(len(z),3,3,COUNT+1)
        corr=self.correct(torch.cat([scores,q.flatten(2),band.flatten(2)],2))
        corr=corr.transpose(1,2).reshape(len(z),3,3,COUNT)
        logits=10.*scores[:,:,0]+1.5*scores[:,:,1]
        if k=="NoUpdate":
            corr=corr*0.
            path=torch.cat([0.*path[...,:COUNT],path[...,COUNT:]],-1)
        logw=logits[:,None,None]+corr+path[...,:COUNT]
        if k=="SharedBand":
            logw=logw.mean(2,True).expand_as(logw)
        weights=logw.softmax(-1)
        # Operators act on signed contrasts, attention on even evidence.
        coeff=pred.transpose(1,2) @ p.unit
        bridge=weights @ coeff
        gate=(path[...,COUNT]-1.3).sigmoid()
        gate=gate*exact[:,None,None].float()
        if k in ("NoLaws","PathDirect"):gate=0.*gate
        if k=="PathPrior":gate=exact[:,None,None].float()+gate*0.
        if k=="SharedBand":gate=gate.mean(2,True).expand_as(gate)
        def combine(j,left,right):
            return gate[:,:,j,None]*bridge[:,:,j,left:right]
        f=torch.cat([combine(0,0,1),combine(1,1,3),combine(2,3,16)],-1)
        # Residual route available even when no atom fits. If missing, bypass
        # the rigid conditional bank (never inject an unmeasured value).
        multiplier=1.-.5*gate
        if k=="PathPrior":multiplier=multiplier*0.
        b=direct @ p.unit
        direct_scaled=torch.cat([b[:,:,:1]*multiplier[:,:,:1],b[:,:,1:3]*multiplier[:,:,1:2],
                                 b[:,:,3:]*multiplier[:,:,2:3]],-1)
        y=(f+direct_scaled) @ p.unit.T
        with torch.no_grad():
            uncertainty=(weights*q.transpose(1,2).transpose(2,3)).sum(3)
            spread=bands(charts-y[:,None],p.unit).mean(1)
            features=torch.cat([pooled,bands(y,p.unit).log1p().flatten(1),spread.log1p().flatten(1),
                                uncertainty.flatten(1),gate.flatten(1)],1)
        return y,scale,self.assess(features).view(len(z),3,3,3)
