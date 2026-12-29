"""Three-time phase recovery from exterior data, with explicit temporal ambiguity.

At three uniform times (-2s,-s,0), a pure real oscillation plus a
spatially and temporally constant offset has an observable phase advance.
Conditional on a sign convention for positive sampled frequency, its
quadrature at -s can be estimated from the same traces. This is a
restricted signal model. Motion, interference and bandwidth violate it.
"""
import math
import torch
from .frames import Public,bands

def ratio(n,d,eps=1.e-12):
    return n/d.clamp_min(eps)


def cross(x,y):
    return x[...,0]*y[...,1]-x[...,1]*y[...,0]


def dot(x,y):
    return (x*y).sum(-1)


def turn(z,q):
    """Rotate a pair of cosine, sine coefficients through q."""
    u,v=z.unbind(-1)
    c,s=q.cos(),q.sin()
    return torch.stack((c*u-s*v,c*v+s*u),-1)


def phase(x,mask,floor=.025):
    """Returns pair of real coefficients, folded phase, residual and mean.

    x [N,3,25]. mask [N,25] is the intersection of observed sites.
    A constant shift in space and time is projected out. An individual
    static site bias is not identifiable from these three samples.
    """
    assert x.shape[1:]==(3,25)and mask.shape==x[:,0].shape
    m=mask.to(x.dtype)
    level=(x*m[:,None]).sum(-1)/m.sum(-1,True).clamp_min(1.)
    a,b,c=((x-level[:,:,None])*m[:,None]).unbind(1)
    z=.5*(a+c)
    power=b.square().sum(1)
    co=ratio((z*b).sum(1),power).clamp(-1.+floor,1.-floor)
    residual=(z-co[:,None]*b).square().sum(1)
    energy=power+z.square().sum(1)
    err=ratio(residual,energy)
    theta=co.acos()
    # Use real differences for both quadratures. A constant offset cancels.
    left,mid,right=x.unbind(1)
    cos=(2*mid-left-right)/((2-2*co)[:,None])
    sin=(right-left)/(2*theta.sin()[:,None])
    raw=torch.stack((cos,sin),-1)*m[...,None]
    return raw,theta,err,(level[:,1]-cos.mul(m).sum(1)/m.sum(1).clamp_min(1.))


def wavevector(z,xy,mask):
    """Shortest-arc phase slope on actual spatial separations.

    The 24 sites form four nearly straight cuts, six stations per cut.
    Use the twelve tangential differences, tolerating an incomplete cut.
    Range-separated radial differences could wrap over many full cycles.
    """
    n=len(z)
    v=z[:,:24].reshape(n,4,6,2)[:,:,:4]
    p=xy[:,:24].reshape(n,4,6,2)[:,:,:4]
    ok=mask[:,:24].reshape(n,4,6)[:,:,:4]
    u,w=v[:,:,:3],v[:,:,1:]
    # Adaptive log-amplitude weighting avoids privileging a winding at a node.
    pair=(ok[:,:,:3]*ok[:,:,1:]).to(z.dtype)
    d=p[:,:,1:]-p[:,:,:3]
    t=torch.atan2(cross(u,w),dot(u,w))
    strength=(dot(u,u)*dot(w,w)).clamp_min(0.).sqrt()*pair
    a=strength[...,None]*d
    b=(a*t[...,None]).sum((1,2))
    denom=(a*d).sum((1,2))
    # The tangent of each cut is parallel to an axis for every layout.
    k=ratio(b,denom)
    err=(t-(k[:,None,None]*d).sum(-1)).square()
    dev=ratio((err*strength).sum((1,2)),strength.sum((1,2)))
    return k,dev


def transport(z,k,xy,mask):
    """Signed carrier contributions after back-rotation to the common center."""
    u=turn(z,-(xy*k[:,None]).sum(-1))
    m=mask.to(z.dtype)
    h=(m[...,None]*u).sum(1)/m.sum(1,True).clamp_min(1.)
    align=ratio(dot(h,h),ratio(dot(u,u).mul(m).sum(-1),m.sum(-1)))
    return h,align.clamp(0.,1.),u


def hypotheses(h,k,theta,s,core):
    """Both temporal representatives of a real signal observed at stride 2.

    The step-1 copies coincide. Return increments -1 to 0, 0 to 1, 1 to 2.
    """
    omega=torch.stack((theta/s,(theta-2*math.pi)/s),-1)
    t=torch.arange(-1,3,device=k.device,dtype=k.dtype)[None,None,:,None]
    # The recovered phasor refers to time -s.
    shift=(k@core.T)[:,None,None,:]-omega[:,:,None,None]*(t+s[:,None,None,None])
    q=turn(h[:,None,None,None,:],shift)[...,0]
    return q.diff(dim=2)


def invert(x,mask,xy,step,core,floor=.025):
    z,theta,err,off=phase(x,mask,floor)
    k,dev=wavevector(z,xy,mask)
    h,align,u=transport(z,k,xy,mask)
    y=hypotheses(h,k,theta,step,core)
    return y,dict(phase=theta,offset=off,rate=k,dev=dev,residual=err,align=align,center=h,aligned=u)
