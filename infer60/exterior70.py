"""Transfer the conditional risk of a signed continuation, using exterior evidence.

All fits in this module are performed within a single hole. Historical
responses are observed on the exterior. A row never uses another query.
"""
from functools import lru_cache
import numpy as np
import torch
from reach53.continuation import solve,WIDTHS
from reach53.aperture import design,CORE,GAPS
from . import secant69 as sec
from .history67 import indices

NAMES=("MeanShell","Zero","AKR","Increment","Phase")
K=len(NAMES)
D=K*K
H=32
UNIT=1.e-24


def ctr(x):return x-x.mean(-1,True)


def rms(x):return x.square().mean(-1,True).clamp_min(1.e-36).sqrt()


def l2(x):return x.square().sum(-1,True).clamp_min(1.e-36).sqrt()


def inner(a,b):return (a*b).mean(-1,True)


def dot(a,b):return a@b.transpose(-1,-2)


def safeunit(v):
    scale=v.abs().amax(-1,True)
    p=torch.frexp(scale).exponent.clamp(-126,126)
    s=torch.ldexp(torch.ones_like(scale),p)
    raw=v/s
    # Inference on very small inputs uses the same exactly reversible
    # power-of-two convention as the earlier H69B comparisons.
    return torch.where(((raw*s)!=v).any(-1,True),torch.ones_like(s),s)


def packet(v,g,a):
    unit=safeunit(v)
    m=torch.ones_like(unit)
    return torch.cat((v/unit,m*(6*GAPS.index(g)+a),m),-1),unit


def packets(net,v,g,a):
    z,s=packet(v,g,a)
    out=torch.cat([net(b) for b in z.flatten(0,-2).split(2048)])
    return out.reshape(*s.shape[:-1],16)*s


@lru_cache(None)
def stencil(g,a,device):
    layout=design(g)[a]
    groups={}
    for j,(x,y,t)in enumerate(layout):groups.setdefault((x,y),{})[t]=j
    xy=np.asarray(list(groups))
    plans=[]
    for t in range(-3,1):
        ids=[i for i,r in enumerate(groups.values())if t in r and t-1 in r]
        if not ids:continue
        m=[list(groups.values())[i] for i in ids]
        i,j=([z[time]for z in m]for time in (t,t-1))
        values=[solve(xy[ids],np.asarray(CORE),r,.003) for r in WIDTHS]
        rec,loo,_,var=zip(*values)
        def tensor(v):return torch.tensor(np.stack(v),device=device,dtype=torch.double)
        plans.append((i,j,tensor(rec),tensor(loo)-torch.eye(len(ids),device=device,dtype=torch.double),tensor(var)))
    assert len(plans[-1][0])==len(xy)
    return plans


def krige(v,g,a):
    """Vectorized AKR, including all past differences in candidate scoring."""
    scale=safeunit(v).double()
    z=(v/scale.to(v)).double()
    spec=stencil(g,a,v.device)
    d=[z[...,i]-z[...,j]for i,j,*_ in spec]
    total=sum(q.shape[-1]for q in d)
    norm=torch.cat(d,-1).square().mean(-1,True).sqrt().clamp_min(1.e-14)
    score=0.
    for w,(_,_,rec,loo,var) in zip(d,spec):
        residual=torch.einsum("...m,lmn->...ln",w/norm,loo)
        score=score+(residual.square()/var+var.log()).sum(-1)
    prob=(-.5*w.size(-1)*score/total).softmax(-1)
    out=(torch.einsum("...m,lmn->...ln",w,rec)*prob[...,None]).sum(-2)
    return (out*scale).to(v)


def features(v,g,a):
    i,j=indices(design(g)[a])
    m=v[...,i.tolist()]-v[...,j.tolist()]
    b=ctr(v-v[...,:1])
    q=v[...,:27].unflatten(-1,(3,9))
    c=q[...,2,:]-2.*q[...,1,:]+q[...,0,:]
    unit=(rms(m).square()+rms(c).square()+.0009*rms(b).square()).sqrt().clamp_min(UNIT)
    t=torch.cat((ctr(m),m*.25),-1)
    def unitvec(x):return x/l2(x)
    f=unitvec(t)
    pos=ctr(v[...,i.tolist()])
    vel=ctr(m)
    phase=(unitvec(pos),unitvec(vel))
    # Pilot kinematics and shape invariants, all even under sign reversal.
    def ratio(x,y):return (rms(x).log()-rms(y).log()).clamp(-16.,16.)
    def co(x,y):return (unitvec(x)*unitvec(y)).sum(-1,True)
    def peaked(x):return unitvec(x).pow(4).sum(-1,True)
    def adjacent(z):
        p=z[...,:8].reshape(*z.shape[:-1],4,2)
        return ratio(p[...,0]-p[...,1],z)
    context=torch.cat([ratio(vel,pos),ratio(c,m),ratio(vel,m),ratio(m,b),co(pos,vel),
                       co(ctr(c),pos[...,:9]),co(ctr(c),vel[...,:9]),peaked(pos),peaked(m),
                       peaked(vel),peaked(c),adjacent(vel),adjacent(pos),
                       (m.mean(-1,True)/unit).abs()],-1)
    return unit,f,phase,context


def phase_kernel(p1,p2):
    x,y=p1
    z,w=p2
    # Two time orientations form a real representation of a Hermitian Gram.
    return .5*(dot(x,z)+dot(y,w)),.5*(dot(x,w)-dot(y,z))


def solve_two(f,p,u,y,fq,pq,uq):
    """Odd increment ridge and joint position/velocity transfer.

    Hold out a whole side of the exterior when constructing training
    residuals. Phase transfer regresses the in-phase continuation with
    quadrature as a nuisance variable. At prediction use both sides.
    """
    def estimate(f,p,u,y,fq,pq,uq):
        k=dot(f,f)
        w=dot(fq,f)@sec.solve(k,.003)
        target=y/u
        vel=w@target
        r,i=phase_kernel(p,p)
        t,j=phase_kernel(pq,p)
        joint=sec.ca(r,i,r)
        bv=torch.cat((t,-j),-1)@sec.solve(joint,.09)
        ph=bv[...,:y.shape[-2]]@target
        return torch.stack((vel,ph),-2)*uq.unsqueeze(-2)
    b,h,_=y.shape
    m=h//2
    # Group by side, repeating the same order for every interval.
    order=torch.arange(h,device=y.device).view(4,2,4).transpose(0,1).reshape(2,m)
    def split(z):return z[:,order]
    def left(z):return split(z).flip(1).reshape(b*2,m,-1)
    def right(z):return split(z).reshape(b*2,m,-1)
    cv=estimate(left(f),tuple(map(left,p)),left(u),left(y),right(f),tuple(map(right,p)),right(u))
    cv=cv.reshape(b,h,2,16)[:,order.flatten().argsort()]
    return cv,estimate(f,p,u,y,fq,pq,uq)


def direction(v,y,u):
    """Tangent matrix at every vertex of the full/centered risk hull."""
    d=y.unsqueeze(-2)-v
    def table(z):
        norm=rms(z)
        g=z/norm
        proj=dot(g,z)/16.
        # < y - v_i, v_j - v_i > / ||y - v_i||
        return (inner(z,g)-proj),norm.squeeze(-1)
    a,r=table(ctr(d))
    b,s=table(d)
    return (.8*a+.2*b)/u.unsqueeze(-2),(.8*r+.2*s)/u


def support(g,a,x,y,q,model,raw=None):
    """x B,H,75, y B,H,16, q B,T,75. Prior and diagnostics per query."""
    assert x.shape[1:]==(H,75)and q.size(2)==75
    b,t=q.shape[:2]
    # A common unit for each *individual* observation vector. No
    # interaction between query columns through the normalization.
    v=torch.cat((x,q),1)
    first=packets(model,v,g,a)if raw is None else raw
    kernel=krige(v,g,a)
    u,f,p,context=features(v,g,a)
    cv,now=solve_two(f[:,:H],tuple(j[:,:H]for j in p),u[:,:H],y,
                     f[:,H:],tuple(j[:,H:]for j in p),u[:,H:])
    bank=torch.cat((first.unsqueeze(-2),torch.zeros_like(first).unsqueeze(-2),
                    kernel.unsqueeze(-2),torch.cat((cv,now),1)),2)
    return bank,u,f,context

STATIC=12+14+2*D
SHIFTS=14*2+4
# 3 H mean/local/worst summaries of risks (+ temporal contrast) and
# 4 directional matrices. 5 unnormalized responses are stored last.
RISKS=4*K
ANGLES=4*D
FEATURES=STATIC+SHIFTS+RISKS+ANGLES
INPUT=FEATURES+K*16


def pool(z,weight):
    v=z.reshape(len(z),4,2,4,-1)
    worst=v.mean(3).flatten(1,2).amax(1,True)
    recent=v[:,2:].flatten(1,3).mean(1,True)-v[:,:2].flatten(1,3).mean(1,True)
    mean=v.flatten(1,3).mean(1,True)
    return torch.cat((mean.expand_as(weight@z),weight@z,worst.expand_as(weight@z),
                      recent.expand_as(weight@z)),-1)


def encode(g,a,x,y,q,model,raw=None):
    bank,u,f,ctx=support(g,a,x,y,q,model,raw)
    hist=bank[:,:H]
    current=bank[:,H:]
    v=ctx[:,H:]
    now=u[:,H:]
    # The loss has the same physical units as the derivative. Cap only
    # covariates subjected to extreme extrapolation. Score unmodified values.
    grad,loss=direction(hist,y,u[:,:H])
    sim=dot(f[:,H:],f[:,:H]).abs()
    w=(sim*6.).softmax(-1)
    diff=ctx[:,:H].mean(1,True)-v
    delta=(w@ctx[:,:H])-v
    shift=torch.cat((diff,delta,sim.amax(-1,True),sim.mean(-1,True),
                    w.square().sum(-1,True),now.log()-u[:,:H].log().mean(1,True)),-1)
    v0=current/now.unsqueeze(-2)
    def gram(z):return (dot(z,z)/16.).flatten(-2)
    layout=(torch.arange(12,device=v.device)==a+6*int(g==14)).to(v).expand(*v.shape[:-1],12)
    # Weight a direction by its sign as well as its magnitude.
    basic=torch.cat((layout,v,gram(v0),gram(ctr(v0))),-1)
    info=torch.cat((basic,shift,pool(loss,w),pool(grad.flatten(-2),w)),-1)
    row=torch.cat((info.asinh().clamp(-12.,12.),v0.flatten(-2)),-1)
    assert row.size(-1)==INPUT
    return row,now,(hist,u[:,:H],loss)
