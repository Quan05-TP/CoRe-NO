"""Learn the subgradient of conditional spatial risk on a signed continuation ray."""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from .aperture_reader import Chord,scale
from .aperture_source import choose
from .frames import risk,objective_pair,dct
from .operator import dense
from .frontier_fit import train

ARMS=("Resolvent","Direction","FreeRay","NoSecant","NoSlope","Uncoupled","FlatRisk","AverageRay")
# Value at 0 plus midpoints. A signed slope lies in [-1,1] by the triangle inequality.
BINS=12
CAP=1.8
DELTA=CAP/BINS


def geometric():
    # Coordinates are centered at the origin. Every purchase includes the 9
    # pilot sites, as well as both latest readings at every acquired site.
    from .aperture import design,GAPS
    parts=[]
    for gap in GAPS:
        for plan in design(gap):
            xy=plan[:,:2].astype(float)+.5
            t=plan[:,2]
            idx=np.flatnonzero(t==0)
            delta=np.linalg.norm(xy[idx,None]-xy[None,idx],axis=-1)
            op=[]
            for j in idx:
                old=np.flatnonzero((xy==xy[j]).all(-1)&(t==-1))
                assert len(old)==1
                op.append(np.eye(75)[j]-np.eye(75)[old[0]])
            op=np.stack(op)
            # A pilot-indexed signed station pair. Radial order does not
            # depend on the input values or on a hidden grid pitch.
            assert np.array_equal(idx[:9],np.arange(18,27))
            ids=np.argsort(delta[:9],axis=1,kind="stable")
            taps=[]
            for k in (slice(1,3),slice(3,6),slice(-6,-3),slice(-3,None)):
                taps.append(op[ids[:,k]].mean(1))
            taps.insert(0,op[:9])
            parts.append(np.concatenate(taps).T)
    return torch.tensor(np.stack(parts),dtype=torch.float32)


def centered(x):return x-x.mean(-1,keepdim=True)


def contrast(q):
    # Local products encode whether opposite fronts agree or cancel.
    z=q.reshape(*q.shape[:-1],5,9)
    a=z[...,:1,:]
    return (a*z).asinh().flatten(-2)


def slopes(y,direction,radii):
    """Exact directional derivative of the centered per-patch RMS along a ray.

    radii multiply the proposed centered field, which may be unnormalized.
    Return derivative per unit RMS of displacement. At a cusp use the
    right-hand derivative, including the mass at zero response.
    """
    x=centered(y)
    p=centered(direction)
    unit=torch.maximum(x.abs().amax(1,True),p.abs().amax(1,True)).clamp_min(1.e-32)
    p,x=p/unit,x/unit
    r=p.square().mean(-1,True).sqrt()
    v=radii[None,:,None]*p[:,None]-x[:,None]
    s=v.square().mean(-1).sqrt()
    u=(v*p[:,None]).mean(-1)/(s*r).clamp_min(1.e-32)
    atom=(x==0).all(1,True)
    return torch.where(atom|(s==0),torch.ones_like(u),u).clamp(-1.,1.)


def solve(curve,kind):
    # Integral of 1{slope < 0} equals the clipped minimizer for a monotone
    # derivative, up to half a bin. Tie rule at the origin favors zero.
    if kind=="AverageRay":return (curve[:,1:]<0).to(curve.dtype).sum(1,True)*DELTA
    d=curve[:,1:]
    if kind in ("Direction","FreeRay"):return torch.ones_like(d[:,:1])
    if kind=="FlatRisk":return (d<0).to(d.dtype).sum(1,True)*DELTA
    lo=d.roll(1,1)
    lo=torch.cat((curve[:,:1],lo[:,1:]),1)
    # Interpolate root in the straddling interval, including the half bin
    # from 0 to the first evaluation. Linear saturating extension at the cap.
    prop=(-lo/(d-lo).clamp_min(1.e-7)).clamp(0.,1.)
    total=prop.sum(1,True)-.5*prop[:,:1]+.5*(d[:,-1:]<0).to(d.dtype)
    return total*DELTA


class Ray(Chord):
    def __init__(self,name,d=192):
        super().__init__("PlainHead",d)
        assert name in ARMS
        self.name=name
        self.register_buffer("pairs",geometric(),persistent=False)
        self.register_buffer("low",torch.from_numpy(dct()[:,1:3].copy()),persistent=False)
        self.register_buffer("radii",torch.cat((torch.zeros(1),(torch.arange(BINS)+.5)*DELTA)),persistent=False)
        self.front=dense(45,d,d)
        self.curve=dense(d+15,d,BINS+1)

    def path(self,p):
        f,g,dt,j,unit=self.charts(p)
        op=self.pairs.index_select(0,p[:,75].long())
        change=torch.bmm(f[:,:,:75],op)
        pair=contrast(change/scale(change,.002))
        if self.name=="NoSecant":pair=pair*0.
        x=self.raw(f)
        t=self.edge(dt)
        state=self.even(torch.cat((x.square().log1p(),(x*t).asinh(),g),-1))
        state=state+self.front(pair)
        for layer in (self.mid,self.end):x,state=layer(x,state,"NoProduct")
        parts=self.back(self.direct(x)+self.route(t*(1.+state.tanh())))
        logits=self.back(self.logits(state))
        z=(parts*logits.softmax(1)).sum(1)
        dc=z.mean(1,True)
        base=z-dc
        if self.name!="NoSlope":base=base*j[:,0].clamp(.04,2.).sqrt()
        # The derivative prediction is conditional on an already constructed
        # direction. Stop gradients through this query and through its features.
        v=centered(parts.detach())
        b=base.detach()
        l=(b@self.low)@self.low.T
        spread=v-v.mean(1,True)
        stats=torch.cat((scale(b).log(),scale(l).log(),scale(b-l).log(),
                    scale(spread.flatten(1)).log(),g[:,0,-5:],
                    *(q.mean(1,True)for q in ((v*b[:,None]).mean(2).asinh(),
                    (v*l[:,None]).mean(2).asinh(),scale(v).squeeze(2).log(),
                    (spread*l[:,None]).mean(2).abs().log1p(),
                    logits.detach().softmax(1).amax(2),change.detach().abs().mean(2).log1p()))),1)
        raw=self.curve(torch.cat((state.mean(1).detach(),stats),1))
        if self.name=="FlatRisk":score=raw
        else:
            rise=F.softplus(raw[:,1:]-1.8).cumsum(1)
            score=torch.cat((raw[:,:1],raw[:,:1]+rise),1)
        return dc,base,score,unit

    def estimate(self,p):
        dc,b,score,unit=self.path(p)
        alpha=solve(score.tanh(),self.name)
        return dc+alpha*b,unit


def objective(net,batch,weight=.36):
    y=batch[:,-17:-1]
    p=choose(batch[:,:-1],batch[:,-1].long())
    return scored(net,p,y)


def scored(net,p,y):
    dc,b,score,unit=net.path(p)
    a,z=objective_pair(y,dc+b,unit)
    err=risk(centered(a),centered(z))
    full=risk(a,z)
    target=slopes(y.detach(),b.detach()*unit,net.radii)
    ce=F.binary_cross_entropy_with_logits(2.*score,.5+.5*target,reduction="none")
    # A direct reader remains a fully competitive control.
    if net.name=="Direction":ce=ce*0.
    if net.name not in ("Uncoupled","Direction"):
        # Decrease angular bias on small but structured variations. Influence
        # stays bounded as the spatial target disappears.
        u=centered(a)
        w=centered(z)
        agree=(u*w).mean(-1)/(scale(u,.036)*scale(w,.036)).squeeze(1)
        err=err-.028*agree
    return (.8*err+.2*full+.14*ce.mean(-1)).mean()


if __name__=="__main__":
    home,slot,forge,old,prior=sys.argv[1:]
    train(Path(home),int(slot),Path(forge),Path(old),Path(prior),ARMS,Ray,objective)
