"""External-flow operator in coordinates of an advected shear layer.

Flow and FlowRidge see identical physical features, output units and envelopes.
FlowStraight removes the circulation displacement from the wake coordinates,
retaining the complete potential-flow field. FlowPotential uses that field alone.
The Gaussian shear is a proxy derived from a velocity deficit, never a measured
vorticity. No pressure taps, volume observations or trajectory IDs are used.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from zero423.followup import panel

VARIANTS = ('Flow', 'FlowRidge', 'FlowStraight', 'FlowPotential')
_PUBLIC = frozenset('x xm q w sx sy mask ctx cm tm ymean ystd smean sstd'.split())


def _check(d):
    if (d.keys() != _PUBLIC or any(d[k].numel() for k in ('sx','sy','mask'))
            or d['ctx'].any() or d['tm'].any()):
        raise ValueError('only external geometry and inflow are allowed')


def _dot(a,b):
    return (a*b).sum(-1,keepdim=True)


def _normal(a):
    return torch.cat((-a[...,1:],a[...,:1]),-1)


def _air(x,valid,q):
    """Hess-Smith on the declared two-sided contour, no pressure readings."""
    if x.shape[1:] != (240,8) or not valid.all() or x[...,7].any():
        raise ValueError('expected 240 external contour nodes without taps')
    sol = panel.solve(F.pad(x[...,:7],(0,2)))
    p,_,speed,e,gamma = sol
    v = panel.predict(sol,q)[:,0,:,:2]/speed
    # Two resampled sides of identical size meet exactly halfway around.
    half = p[0].size(1)//2
    nose,tail = p[0][:,half:half+1],p[0][:,:1]
    chord = (tail-nose).norm(dim=-1,keepdim=True)
    body = x[...,:2]*x.new_tensor([8.,4.])
    r = (q*x.new_tensor([8.,4.])-tail)/chord
    distance = torch.cdist(q*x.new_tensor([8.,4.]),body).amin(2,keepdim=True)/chord
    circulation = gamma[:,:1,None]*p[2].sum(1)[:,None,None]/chord
    pos = _dot(body-nose,_normal((tail-nose)/chord))/chord
    thickness = pos.amax(1,keepdim=True)-pos.amin(1,keepdim=True)
    width = .012+.08*thickness
    shape = torch.cat((speed.log()-4, e[...,1:]*6, circulation,
                       thickness*6, pos.mean(1,keepdim=True)*30, width*40),-1)
    return r,e,speed,v,circulation,distance,width,shape,chord


def _circle(x,rim):
    """Recover both physical coordinate scales in diameters from an ellipse."""
    weight = rim[...,None].double()
    n = weight.sum(1,keepdim=True)
    if (n<5).any():
        raise ValueError('incomplete cylinder')
    mean = (weight*x).sum(1,keepdim=True)/n
    sd = ((weight*(x-mean).square()).sum(1,keepdim=True)/n).sqrt().clamp_min(1.e-10)
    z = (x-mean)/sd
    a = torch.cat((z.square(),z),-1)*weight
    at = a.transpose(1,2)
    coeff = torch.linalg.solve(at@a,at@weight).transpose(1,2)
    power,linear = coeff.chunk(2,-1)
    shift = -.5*linear/power
    axes = ((1+_dot(power,shift.square()))/power).sqrt()
    if not torch.isfinite(axes).all():
        raise ValueError('invalid cylinder geometry')
    return mean+shift*sd,2*axes*sd


def _cylinder(x,valid,q):
    """Inlet quadratic profile and circular potential disturbance, in diameters."""
    inlet = (x[...,2]==1)&valid
    rim = (x[...,3]==1)&valid
    if (inlet.sum(1)<2).any() or not (inlet^rim).eq(valid).all():
        raise ValueError('expected disjoint inlet and cylinder')
    center,diam = _circle(x[...,:2],rim)
    r = (q-center)/diam
    # Fit a vector-valued profile using only inlet velocities.
    def poly(y):
        z = 2*y-1
        return torch.cat((torch.ones_like(z),z,z.square()),-1)
    a = poly(x[...,1:2])*inlet[...,None]
    at = a.transpose(1,2)
    profile = torch.linalg.solve(at@a + 1.e-7*torch.eye(3,device=x.device,dtype=x.dtype),
                                 at@x[...,4:6])
    u = poly(center[...,1:2])@profile
    speed = u.norm(dim=-1,keepdim=True).clamp_min(1.e-7)
    e = u/speed
    radius = r.norm(dim=-1,keepdim=True).clamp_min(.5)
    n = r/radius
    v = poly(q[...,1:2])@profile/speed + (.5/radius).square()*(e-2*n*_dot(n,e))
    # Integral of background vorticity over the circular cross section.
    grad = (profile[:,1:2]+2*(2*center[...,1:2]-1)*profile[:,2:3])*2*diam[...,1:]
    circulation = -math.pi/4*_dot(grad,e)/speed
    width = torch.full_like(speed,.43)
    radius_m = x[...,6:7].masked_fill(~valid[...,None],0.).amax(1,keepdim=True)
    time = x[...,7:8].masked_fill(~valid[...,None],0.).amax(1,keepdim=True)
    shape = torch.cat((speed.log(),center[...,1:2]*2-1,circulation,
                       diam[...,1:]*4, radius_m*20, time*2-1),-1)
    return r,e,speed,v,circulation,radius-.5,width,shape,2*radius_m


def _features(x,mask,q,air,straight):
    adapter = _air if air else _cylinder
    r,e,speed,v,g,d,width,shape,length = adapter(x,mask,q)
    s = _dot(r,e)
    t = _dot(r,_normal(e))
    # First-order streamline shift from a bound vortex 3/4 of a length
    # upstream of the discharge point. Straight is the matched ablation.
    downstream = s.clamp_min(0)
    shift = g/(2*math.pi)*torch.log1p(downstream/.75)
    eta = (t if straight else t-shift)/(width*(1+downstream).sqrt())
    gate = torch.sigmoid(s/width)
    wake = gate*(-.5*eta.square()).exp()
    shear = -eta*wake
    wide = gate*(-.125*eta.square()).exp()
    along = _dot(v,e)-1
    across = _dot(v,_normal(e))
    cp = .5*(1-_dot(v,v))
    local = torch.cat((s.asinh(),t.asinh(),1/(1+d),along,across,cp,
                       gate,wake,shear,wide,-.5*eta*wide,(1-eta.square())*wake,
                       (eta/2).tanh(),(d/width+1).reciprocal(),(1+downstream).rsqrt(),
                       torch.ones_like(s)), -1)
    # The interaction basis is shared by the linear and nonlinear heads.
    feat = torch.cat((local, (local[...,6:12,None]*shape[:,:,None]).flatten(2),
                      shape.expand(-1,q.size(1),-1)), -1)
    if air:
        base = torch.cat((v*speed,cp*speed.square(),torch.zeros_like(s)), -1)
        # A wake and a near-wall envelope prevent a correction far outside
        # the sampled transport region. nut has units speed times chord.
        support = (wide+(-d/width).exp()).clamp_max(1.)
        scale = torch.cat((.04*speed.expand_as(v),.04*speed.square().expand_as(s),
                           .0002*speed*length*support), -1)
    else:
        base = F.pad(v*speed,(0,2))
        scale = F.pad(.5*speed.expand_as(v),(0,2))
    return dict(features=feat.float(),base=base.float(),scale=scale.float())


class Flow(nn.Module):
    """Cache physical fields once; pointwise heads have no query-set dependence."""
    def __init__(self,train,variant='Flow'):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        public = {k:v for k,v in train.items() if k!='y'}
        _check(public)
        self.air = bool(train['cm'][0,3])
        self.variant = variant
        expected = train['cm'].new_tensor([True,True,self.air,self.air])
        if not train['cm'].eq(expected).all():
            raise ValueError('expected AR or CY')
        self.register_buffer('mu',train['ymean'][:1,None].clone())
        self.register_buffer('sd',train['ystd'][:1,None].clone())
        if variant=='FlowRidge':
            d = self.encode(public)
            self.register_buffer('coef',self._fit(d,train['w'],train['y']))
        elif variant!='FlowPotential':
            self.head = nn.Sequential(nn.Linear(58,96),nn.SiLU(),nn.Linear(96,96),
                                      nn.SiLU(),nn.Linear(96,4))
            nn.init.zeros_(self.head[-1].bias)

    @torch.no_grad()
    def encode(self,public):
        _check(public)
        chunks = []
        for i in range(0,len(public['x']),32):
            x,mask,q = [public[k][i:i+32] for k in ('x','xm','q')]
            x = x.masked_fill(~mask[...,None],0)
            chunks.append(_features(x.double(),mask,q.double(),self.air,
                                    self.variant=='FlowStraight'))
        d = {k:torch.cat([c[k] for c in chunks]) for k in chunks[0]}
        d['base'] = (d['base']-self.mu)/self.sd
        d['scale'] = d['scale']/self.sd
        return d

    @staticmethod
    @torch.no_grad()
    def _fit(d,w,y):
        # Solve per-channel ridge for the exact same standardized, quadrature
        # weighted objective used by the runner, including dimensional gates.
        x = d['features'].flatten(0,1).double()
        weight = w.flatten().double().clamp_min(0).sqrt()[:,None]
        target = (y-d['base']).flatten(0,1).double()*weight
        amp = d['scale'].flatten(0,1).double()*weight
        reg = .0001*len(w)*torch.eye(x.size(1),device=x.device,dtype=x.dtype)
        coef = []
        for j in range(4):
            a = x*amp[:,j:j+1]
            coef.append(torch.linalg.solve(a.T@a+reg,a.T@target[:,j]))
        return torch.stack(coef,-1).float()

    def forward(self,d):
        if d.keys() != {'features','base','scale'}:
            raise ValueError('expected encoded external flow')
        if self.variant=='FlowPotential':
            return d['base']
        y = d['features']@self.coef if self.variant=='FlowRidge' else self.head(d['features'])
        return d['base']+d['scale']*y
