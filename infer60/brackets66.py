"""Directional order intervals for recovery under an unknown contrast profile.

All tables use public addresses only. Runtime inference observes a single row.
The exact order statements apply to one bounded monotone traveling profile.
The source-learned composite estimator remains an empirical model.
"""
import numpy as np
import torch
from torch import nn
from reach53.aperture import GAPS,design,CORE
from reach53.continuation import WIDTHS,solve

# Use a small angular offset to avoid axis ties in the deployed approximation.
# Signed amplitude is inferred from the observations. We only need half a
# turn, with both signs for the temporal coordinate.
ANGLES=(np.arange(16)+.5)*np.pi/16
SPEEDS=(-7.,-3.5,-1.5,-.6,-.18,.18,.6,1.5,3.5,7.)
VECTORS=np.array([(np.cos(a),np.sin(a),-s)for a in ANGLES for s in SPEEDS])
QUERY=np.array([(i,j,t) for t in (-1,0) for i,j in CORE])
R=len(VECTORS)
CHANNELS=("gain","risk","from_null","outside","violation","transport","concentration",
          "saturation","mean_speed","speed_spread","width","kernel_mass","change",
          "agreement","evidence","intercept","plane_mass","front_mass")


def positions(addr):
    z=np.asarray(addr,dtype="d").copy()
    z[:,:2]+=.5
    return VECTORS@z.T


def exclusion(a):
    """The exact infimum of uniform observational perturbations needed
    for a nondecreasing profile, for strictly ordered inputs.
    """
    left=a.cummax(-1).values
    return (left-a).amax(-1)*.5


def geometry(plan):
    """Indices of ordered measurements bracketing each latent site."""
    now=positions(plan)
    q=positions(QUERY)
    idx=now.argsort(1)
    z=np.take_along_axis(now,idx,1)
    assert np.diff(z,axis=1).min()>1.e-10
    r=(z[:,:,None]<q[:,None]).sum(1)
    assert (r>0).all()and (r<z.shape[1]).all()
    lo,hi=np.take_along_axis(z,r-1,1),np.take_along_axis(z,r,1)
    assert np.all(lo<q)and np.all(q<hi)
    return idx,r,(q-lo)/(hi-lo),hi-lo


def akr_tables(plan):
    """An independent packed representation of all consecutive AKR residuals."""
    groups={}
    for j,(a,b,t)in enumerate(plan):groups.setdefault((a,b),{})[t]=j
    sites=np.asarray(list(groups))
    core=np.asarray(CORE)
    contrasts=[]
    for t in range(-3,1):
        ids=[i for i,h in enumerate(groups.values())if t-1 in h and t in h]
        if not ids:continue
        histories=[list(groups.values())[i]for i in ids]
        d=np.stack([np.eye(75)[a[t]]-np.eye(75)[a[t-1]] for a in histories])
        contrasts.append((sites[ids],d))
    n=sum(len(a) for a,b in contrasts)
    assert np.array_equal(contrasts[-1][0],sites)
    scales=[]
    forecasts=[]
    errors=[]
    for r in WIDTHS:
        vv=[]
        for xy,d in contrasts:
            w,loo,_,var=solve(xy,core,r,.003)
            vv.extend(np.log(var))
            e=(d.T@loo-d.T)/np.sqrt(var)
            errors.append(e)
        forecasts.append(d.T@w)
        scales.append(np.mean(vv))
    maps=np.concatenate([np.concatenate([d.T for xy,d in contrasts],1),
                     np.concatenate(errors,1),np.concatenate(forecasts,1)],1)
    # Layouts have different counts of time contrasts. Pad only residuals.
    m=np.zeros((75,64*(len(WIDTHS)+1)+16*len(WIDTHS)))
    assert n<=64
    m[:,:64*(1+len(WIDTHS))].reshape(75,1+len(WIDTHS),64)[:,:,:n]=maps[:,:n*(1+len(WIDTHS))].reshape(75,-1,n)
    m[:,64*(1+len(WIDTHS)):]=maps[:,n*(1+len(WIDTHS)):]
    return m,np.array(scales),np.array([n,len(sites)])


class Kernel(nn.Module):
    def __init__(self):
        super().__init__()
        tables=[akr_tables(p)for g in GAPS for p in design(g)]
        for name,block in zip(("maps","var","size"),zip(*tables)):
            self.register_buffer(name,torch.tensor(np.stack(block),dtype=torch.float32),persistent=False)

    def forward(self,v,code):
        h=torch.bmm(v[:,None],self.maps.index_select(0,code)).squeeze(1)
        size=self.size.index_select(0,code)
        sites=size[:,1:]
        residuals,values=h.split([64*(len(WIDTHS)+1),16*len(WIDTHS)],1)
        squares=residuals.reshape(len(h),-1,64).square().sum(2)
        cost=squares[:,1:]/squares[:,:1].clamp_min(1.e-26)+self.var.index_select(0,code)
        w=(-.5*cost*sites).softmax(1)
        forecasts=values.view(-1,len(WIDTHS),16)
        mean=torch.bmm(w[:,None],forecasts).squeeze(1)
        return mean,w,forecasts,cost

def scan(h):
    # Prefix and suffix extrema yield the distance to the closer monotone
    # cone. Flipping the sign never changes the spatial addresses.
    f=h.flip(2)
    high=torch.cummax(h,2).values
    low=torch.cummin(h,2).values
    right_high=torch.cummax(f,2).values.flip(2)
    right_low=torch.cummin(f,2).values.flip(2)
    up=(high-h).amax(2,True)*.5
    down=(h-low).amax(2,True)*.5
    # Deterministic odd tie-break at nonconstant rows.
    extreme=h.gather(2,h.abs().argmax(2,True))
    pos=(up<down)|((up==down)&(extreme>=0.))
    s=2.*pos.to(h.dtype)-1.
    eps=torch.minimum(up,down)
    return torch.where(pos,high,low)*s,torch.where(pos,right_low,right_high)*s,s,eps


def interval(lo,hi,sgn,eps,r,mix):
    lower=lo.gather(2,r-1)-eps
    upper=hi.gather(2,r)+eps
    point=(lo+hi)*.5
    left=point.gather(2,r-1)
    right=point.gather(2,r)
    # First take the midpoint of the feasible band at every address.
    # The second construction interpolates *one* corrected profile through
    # all measured knots. Arbitrary interpolation within pointwise bands
    # would not preserve the order of a joint completion.
    def centered_change(v):
        delta=sgn*(v[:,:,16:]-v[:,:,:16])
        return delta-delta.mean(2,True)
    middle=centered_change(.5*(lower+upper))
    linear=centered_change(left+(right-left)*mix)
    return middle,linear,(upper-lower).clamp_min(0.)*.5


def make_table(device,n):
    items=[geometry(p[:n])for gap in GAPS for p in (design(gap)[:1] if n==27 else design(gap))]
    return [torch.as_tensor(np.stack(c),device=device,dtype=t)for c,t in zip(zip(*items),
                    (torch.long,torch.long,torch.float32,torch.float32))]


class Order(nn.Module):
    def __init__(self,n=75):
        super().__init__()
        self.n=n
        for key,table in zip(("idx","right","mix","length"),make_table("cpu",n)):
            self.register_buffer(key,table,persistent=False)
        self.register_buffer("velocity",torch.tensor(-VECTORS[:,2],dtype=torch.float32),persistent=False)

    @torch.no_grad()
    def forward(self,x,code):
        idx=self.idx.index_select(0,code)
        h=x[:,None,:].expand(-1,R,-1).gather(2,idx)
        lo,hi,s,eps=scan(h)
        r=self.right.index_select(0,code)
        mix=self.mix.index_select(0,code)
        center,linear,half=interval(lo,hi,s,eps,r,mix)
        # A monotone interpolating profile witnessing a bounded mismatch
        # at the *observations* can be chosen by inserting those readings
        # into the sorted list and taking a running maximum. The midpoint
        # curve respects every earlier lower and later upper constraint.
        span=h.amax(2)-h.amin(2)
        step=(h[:,:,1:]-h[:,:,:-1])*s
        negative=(-step).relu().sum(2)
        gap=self.length.index_select(0,code).mean(2)
        rtol=half[:,:,:16]+half[:,:,16:]
        bound=rtol.square().mean(2).sqrt()
        return dict(center=center,linear=linear,eps=eps[:,:,0],span=span,step=step,half=half,
                    bound=bound,gap=gap,sign=s[:,:,0],negative=negative)
