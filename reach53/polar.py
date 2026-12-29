"""Conditional spatial medians for a limited exterior packet.

Estimate the conditional first variation in *all* centered directions at zero.
Use a normalized dual vector to propose a signed spatial direction, a separate
atom head to decide whether any direction helps, then learn a radial response.
The target is the last central increment. All statistics refer to this packet.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .aperture_reader import scale
from .frames import objective_pair,risk
from .frontier import centered
from .horizon_readers import Control,build as original
from .operator import dense
from .disjoint_fit import loss as old_loss

ARMS=("Polar","FreePolar","SmoothPolar","NoAtom","Stationary","NoDual","Impulse","PolarSlope",
      "PolarUnit","PolarWide","NoDC","Joint")
REF=("SignedMLP","SelfScale","FullSlope","Neighbor")
ALL=ARMS+REF


def magnitude(x,eps=1.e-8):
    return x.square().mean(-1,True).clamp_min(eps*eps).sqrt()


def direction(x,eps=1.e-8):
    return x/magnitude(x,eps)


def witness(t,eps=0.):
    """Returns the unit sign and the mass indicator. Exact zero is an atom."""
    maxabs=t.abs().amax(-1,True)
    atom=(maxabs<=eps).to(t.dtype)
    v=t/maxabs.clamp_min(1.e-30)
    return direction(v)*(1.-atom),atom


def labels(y):
    # An equal set of 16 nonzero floats is also zero in the quotient.
    return witness(centered(y-y[:,:1]))


class Polar(Control):
    def __init__(self,name):
        super().__init__("SignedMLP")
        assert name in ARMS
        self.name=name
        width=512 if name=="PolarWide"else 384
        del self.mlp
        # Share evaluation over the 8 squares and the sign pair. Single trunk
        # predicts the dual unit field, a companion physical field, and atom.
        self.body=nn.Sequential(dense(680,width,width),nn.SiLU(),dense(width,256,48))
        self.score=dense(14,96,2)

    def path(self,p):
        x,g,d,j,unit=self.charts(p)
        a=self.body(torch.cat((x,g),-1))
        b=self.body(torch.cat((-x,g),-1))
        dual,base,_=(.5*(a-b)).split(16,-1)
        s=.5*(a+b)
        field=self.back(base)
        z=field.mean(1)
        dc=z.mean(1,True)
        base=centered(z)
        dual=centered(self.back(dual).mean(1))
        atom=s[:,:,0].mean(1,True)-3.
        radius=magnitude(dual)
        margin=radius-atom.sigmoid()
        if self.name=="NoAtom":margin=radius
        sign=direction(dual)
        features=torch.cat((s[:,:,1:11].mean(1),
                            scale(base).log(),scale(dual).log(),
                            j[:,0].log(),atom),1)
        state=self.score(features)
        # The DC and direct side branch serve the uncentered risk on all arms.
        radial=F.softplus(state[:,:1]-1.)
        pole=F.relu(margin)*radial
        if self.name=="SmoothPolar":pole=F.softplus(40.*margin)*.025*radial
        if self.name=="Stationary":pole=radial*radius
        if self.name=="PolarUnit":pole=F.relu(margin)*scale(base)/radius.clamp_min(.01)+0.*radial
        if self.name=="PolarSlope":pole=pole*j[:,0].clamp(.04,2.).sqrt()
        out=pole*sign
        if self.name=="Impulse":out=base*F.relu(margin)+0.*out
        if self.name=="NoDual":out=base+0.*out
        if self.name in ("Polar","PolarWide","NoDC","Joint","FreePolar"):
            # Smooth rotation within a half-space in the estimated
            # geometry. Keep only the transverse portion of the direct field.
            transverse=base-(base*sign).mean(1,True)*sign
            if self.name=="FreePolar":out=out+transverse
            else:
                confidence=atom.sigmoid()/radius.clamp_min(1.e-6)
                width=(1.-confidence.square()).clamp_min(1.e-6).sqrt()
                cos=1.-(.96*state[:,1:2].sigmoid())*(1.-confidence.clamp(0.,1.))
                sin=(1.-cos.square()).clamp_min(1.e-10).sqrt()
                # At a collapsed cone the radius is exactly zero.
                step=direction(transverse,.0001)*torch.minimum(width,sin)
                out=pole*(sign*cos+step)
        return dc,out,unit,dual,atom,base,margin

    def estimate(self,p):
        dc,z,u,*_=self.path(p)
        return dc+z,u

    def certificate(self,p):
        return self.path(p)[-1]


def build(name):return Polar(name)if name in ARMS else original(name)


def objective(net,row,weight=.36):
    if net.name in REF:return old_loss(net,row,weight)
    y=row[:,77:]
    dc,z,u,dual,atom,base,margin=net.path(row[:,:77])
    a,v=objective_pair(y,z+dc,u)
    _,b=objective_pair(y,base+dc,u)
    sign,mass=labels(y)
    direct=risk(centered(a),centered(b))
    first=(dual-sign).square().mean(-1)
    atomloss=F.binary_cross_entropy_with_logits(atom,mass,reduction="none").squeeze(1)
    task=.8*risk(centered(a),centered(v))+.2*risk(a,v)
    # All losses share a trunk, so finite models can trade calibration for accuracy.
    gamma=0. if net.name=="NoDual"else .24 if net.name=="Joint"else .72
    if net.name=="NoDC":task=risk(centered(a),centered(v))
    aux=0. if net.name=="NoDual"else .12
    return (task+gamma*(first+.25*atomloss)+aux*direct).mean()
