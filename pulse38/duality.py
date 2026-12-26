"""Diagnostics after the H38 freeze. No trained or scoring entry point imports this.

The exact critical relative-entropy radius in THEORY.md admits a concave
dual with just as many variables as bands. Evaluate at finite tilts to get
lower bounds. The upper check uses a feasible-law construction in floating
point. Neither this solver nor its diagnostics choose the H38 forecast.
"""
from typing import NamedTuple
import torch


class Frontier(NamedTuple):
    lower: torch.Tensor
    upper: torch.Tensor
    tilt: torch.Tensor
    residual: torch.Tensor


def _check(w):
    assert w.ndim==2 and w.dtype==torch.double
    assert torch.isfinite(w).all() and (w>=0).all()
    torch.testing.assert_close(w.sum(1),torch.ones_like(w[:,0]),rtol=0.,atol=1.e-11)


def logmass(w):
    return torch.where(w>0.,w.log(),-torch.inf)


def radius_gain(g,w,iters=48):
    """KL cost to make the expected gain nonpositive for one fixed action."""
    _check(w)
    assert g.shape==w.shape and torch.isfinite(g).all()
    lw=logmass(w)
    y=g/g.abs().amax(1,True).clamp_min(1.e-150)
    active=(y*w).sum(1,True)>0.
    neg=((y<0.)&(w>0.)).any(1,True)
    def mean(t):return (y*(lw-t*y).softmax(1)).sum(1,True)
    lo=torch.zeros_like(y[:,:1])
    hi=lo+1.
    for _ in range(22):hi=torch.where(mean(hi)>0.,2.*hi,hi)
    for _ in range(iters):
        t=(lo+hi)*.5
        ok=mean(t)>0.
        lo=torch.where(ok,t,lo)
        hi=torch.where(ok,hi,t)
    # Still a lower bound if the initial grid did not bracket the root.
    cost=-(lw-lo*y).logsumexp(1,True)
    limit=-(w*(y==0.)).sum(1,True).log()
    return torch.where(active,torch.where(neg,cost,limit),0.).clamp_min(0.)


def atoms(v):
    yy=v[:,:,:1]
    xx,xy=v[:,:,1:].chunk(2,2)
    ok=yy>0.
    z=torch.where(ok,xy/torch.where(ok,yy,1.).sqrt(),0.)
    return z,torch.where(ok,0.,xx)


def evaluate(z,d2,lw,t,smooth=0.):
    """Return minus log partition, mean exposed support, law and support."""
    r=t[:,None,:]
    amp=(d2*r.square()).sum(2).clamp_min(0.)
    denom=(amp+smooth**2).sqrt()
    # At d2 = 0 the exposed support is a singleton. At the centre
    # of a flat face use 0 in the exposed ellipsoid.
    k=z-d2*r/denom.clamp_min(1.e-150)[:,:,None]
    a=lw-(z*r).sum(2)+denom
    q=a.softmax(1)
    m=(q[:,:,None]*k).sum(1)
    return -a.logsumexp(1,True),m,q,k


def covariance(x,w):
    return (x*w[:,:,None]).transpose(1,2)@x


def _upper(k,q,lw):
    """Correct the tilted law by an affine factor to cancel the moments."""
    m=(q[:,:,None]*k).sum(1,True)
    x=k-m
    c=covariance(x,q)
    h=(torch.linalg.pinv(c,rtol=1.e-12,hermitian=True)@m.transpose(1,2))
    p=q*(1.-(x@h).squeeze(2))
    p=p.clamp_min(0.)
    p=p/p.sum(1,True).clamp_min(1.e-100)
    residual=(p[:,:,None]*k).sum(1).abs().amax(1,True)
    kl=torch.where(p>0.,p*(p.log()-lw),0.).sum(1,True)
    usable=(residual<2.e-11)&((p.sum(1,True)-1.).abs()<1.e-12)
    return torch.where(usable,kl,torch.inf),residual


def solve(v,w,steps=22):
    """v is [squared truth RMS, per-band power, cross alignment].

    Return the best lower bound, numerical upper estimate and scaled
    original-coordinate tilt. Infinity for upper means no estimate.
    """
    _check(w)
    assert v.shape[:2]==w.shape and (v.size(2)-1)%2==0
    assert (v[:,:,:1]>=0.).all() and torch.isfinite(v).all()
    z,d2=atoms(v)
    assert (d2>=0.).all()
    lw=logmass(w)
    scale=((w[:,:,None]*(z.square()+d2)).sum(1)).sqrt().clamp_min(1.e-75)
    z,d2=z/scale[:,None],d2/scale[:,None].square()
    t=torch.zeros_like(scale)
    eye=torch.eye(t.size(1),device=t.device,dtype=t.dtype)
    best=t[:,:1].clone()
    tilt=t.clone()
    for j in range(steps):
        s=1.e-4 if j<3 else 1.e-8 if j<7 else 1.e-13
        f,m,q,k=evaluate(z,d2,lw,t,s)
        c=covariance(k-m[:,None],q)
        # Curvature of the support penalty at atoms with zero response.
        a=d2*t[:,None]
        r2=(a*t[:,None]).sum(2)+s*s
        coeff=q*r2.rsqrt()
        c=c+torch.diag_embed((coeff[:,:,None]*d2).sum(1))-covariance(a,coeff/r2)
        shift=torch.diagonal(c,dim1=-2,dim2=-1).abs().mean(1).clamp_min(1.)
        d=torch.linalg.solve(c+1.e-10*shift[:,None,None]*eye,m[:,:,None]).squeeze(-1)
        d=d/(d.abs().amax(1,True)/64.).clamp_min(1.)
        # Per-row backtracking keeps the last ascent even if the full
        # Newton step was inappropriate near a singular law.
        trial=t
        for _ in range(10):
            u=t+d
            val=evaluate(z,d2,lw,u,s)[0]
            take=val>f
            trial=torch.where(take,u,trial)
            f=torch.maximum(f,val)
            d=d*.5
        t=trial
        radius=evaluate(z,d2,lw,t)[0]
        tilt=torch.where(radius>best,t,tilt)
        best=torch.maximum(radius,best)
    _,_,q,k=evaluate(z,d2,lw,tilt,1.e-13)
    upper,residual=_upper(k,q,lw)
    return Frontier(best,upper,tilt/scale,residual)


def demo():
    import math
    from . import admissible as A
    torch.manual_seed(390112)
    torch.set_num_threads(1)
    def one(xs,weights):
        w=torch.tensor([weights],dtype=torch.double)
        x=torch.tensor([xs],dtype=torch.double)
        v=torch.stack([x.square(),torch.ones_like(x),x],2)
        ans=solve(v,w,steps=36)
        target=-.5*math.log(.84)
        torch.testing.assert_close(ans.lower,torch.full_like(ans.lower,target),rtol=0.,atol=1.e-10)
        torch.testing.assert_close(ans.lower,ans.upper,rtol=0.,atol=1.e-10)
        a=radius_gain(x.sign(),w)
        if xs[1]!=0.:torch.testing.assert_close(a,ans.lower)
        return float(ans.lower)
    print("opposite",one([1.,-1.],[.7,.3]),"zero",one([.05,0.],[.7,.3]))
    w=torch.tensor([[.5,.5],[.5,.5],[.5,.5],[1.,0.]],dtype=torch.double)
    g=torch.tensor([[1.,-2.],[0.,1.],[2.,1.],[2.,-1.]],dtype=torch.double)
    r=radius_gain(g,w)
    assert r[0]==0. and abs(r[1]-math.log(2.))<1.e-12 and r[2:].isinf().all()
    # A degenerate hull, a boundary face and a vanishing band.
    z=torch.tensor([[[1.,0.],[1.,0.]],[[1.,0.],[0.,0.]]],dtype=torch.double)
    a=solve(torch.cat([z[:,:,:1]*0.+1.,z.square(),z],2),w[:2])
    assert a.lower[0]>100. and a.upper[0].isinf()
    assert abs(a.lower[1]-math.log(2.))<1.e-7
    # Construct many laws with an explicit origin in the support
    # hull. Compare to a feasible KL via the known balancing weights.
    n=120
    z=torch.randn(n,21,4,dtype=torch.double)
    z=torch.cat([z,-z],1)
    w=torch.randn_like(z[:,:,0]).softmax(1)
    v=torch.cat([torch.ones_like(z[:,:,:1]),z.square()*4,z],2)
    a=solve(v,w)
    assert (a.lower>=0.).all()
    assert (a.upper<=(-torch.log(42*w)).mean(1,True)+1.e-8).all()
    torch.testing.assert_close(a.lower,a.upper,atol=1.e-9,rtol=0.)
    # Every attainable finite gain is also a strict directional gain,
    # and a finite-temperature value below that gain is conservative.
    h=A.choose(v,w,.02+0.*w[:,:1])
    act=h[:,:4]
    e=A.margin.evaluate(v,act)[0]
    cost=radius_gain(e,w)
    assert (cost<=a.upper+1.e-9).all()
    assert (cost[h[:,7]>0.]>.02-1.e-11).all()
    assert (a.lower[h[:,7]>0.]>.02-1.e-11).all()
    # Signed permutations and positive rescaling within bands are
    # changes of coordinates at the origin, thus preserve the radius.
    f=torch.tensor([.002,-30.,2.,-100.],dtype=z.dtype)
    b=solve(torch.cat([v[:,:,:1],v[:,:,1:5]*f.square(),z*f],2),w)
    torch.testing.assert_close(a.lower,b.lower,atol=1.e-10,rtol=0.)
    print("checked 120 four-band laws, abstention, boundary and invariant radii")


if __name__=="__main__":demo()
