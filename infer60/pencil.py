"""Fit a local differential operator pencil using exterior increments only.

The unknown coefficient of each candidate is solved on the *current*
exterior. Candidate responses and their GLS ambiguity are continued into
the hole together. No target system, numerical solver or estimated global
length scale is available to this code.
"""
import numpy as np
import torch
from torch import nn
from reach53.aperture import design, CORE, GAPS

# Spatial length measured in sensor grid units, not physical mesh units.
LENGTHS=(1.35,3.3,6.6,12.,22.,44.)
# Order zero, first order oriented derivative, isotropic Laplacian,
# Helmholtz band, and the fourth derivative. A free sign covers +/- axes.
TAGS=("free","identity","drift","laplace","band","biharmonic")
REGIMES=("main","scalar","static","rough","axis","smooth")
WIDTH=32
N=16


def dictionary(regime="main"):
    assert regime in REGIMES
    for scale in LENGTHS:
        for name in TAGS:
            if regime=="scalar" and name not in ("identity","free"):continue
            if regime=="static" and name!="free":continue
            if regime=="axis" and name not in ("free","drift"):continue
            for direction in range(4 if name=="drift" else 1):
                yield (scale,name,direction)


def moment(x,scale,name,direction):
    """Return covariances of U, G U and U at spatial points x.

    The base spectrum is N(0,I) in nondimensional frequencies. Polynomials
    use q=|k|^2. Moments of q^m exp(ik.r) are 2^m m! L_m(|r|^2/2) K.
    """
    d=(x[:,None]-x[None])/scale
    r=(d*d).sum(2)*.5
    base=np.exp(-r)
    if name=="free":
        return base,np.zeros_like(r),base
    if name=="drift":
        angle=np.pi*direction/4
        w=d@np.array([np.cos(angle),np.sin(angle)])
        return base,-w*base,(1.-w*w)*base
    poly={"identity":[1.],"laplace":[0.,-1.],"band":[0.,1.,-.125],
          "biharmonic":[0.,0.,-1.]}[name]
    def apply(c):
        return base*np.polynomial.laguerre.lagval(r,c*np.array([1.,2.,8.,48.,384.])[:len(c)])
    cross=apply(poly)
    resp=apply(np.convolve(poly,poly))
    s=np.sqrt(resp[0,0])
    return base,cross/s,resp/(s*s)


def contrasts(n):
    # Orthonormal coordinates on the centered n-vector. Unlike a ridge on
    # raw levels this removes an arbitrary background shift exactly.
    v=np.eye(n)
    t=np.ones(n)/np.sqrt(n)
    t[-1]+=1.
    return (v-2.*np.outer(t,t)/t.dot(t))[:-1]


def observation(z):
    # The off-axis landmark remains available to the H53 base.
    i=np.flatnonzero((z[:,2]==0)&(np.arange(len(z))!=26))
    j=[np.flatnonzero((z[:,2]==-1)&(z[:,:2]==z[k,:2]).all(1)).item()for k in i]
    x=z[i,:2]+.5
    assert x.shape[0]<=WIDTH and np.allclose(x.mean(0),0.)
    e=np.eye(75)
    q=contrasts(len(i))
    def extend(m):
        return np.pad(m,((0,WIDTH-len(m)),(0,0)))
    return x,q,np.concatenate([extend(q@e[j]),extend(e[i]),extend(e[j])])


def conditional(x,q,spec,regime):
    """Whiten exterior and condition centered targets in double precision."""
    scale,name,direction=spec
    n=len(x)
    z=np.concatenate([x,np.asarray(CORE)+.5])
    b,c,h=moment(z,*spec)
    lam={"rough":.09,"smooth":.000025}.get(regime,.0025)
    # Unresolved additive dynamics prevent forced perfect agreement.
    if name!="free":h=.92*h+.08*b
    if name!="free":c=np.sqrt(.92)*c
    nobs=n-1
    transform=np.zeros((nobs+N,len(z)))
    transform[:nobs,:n]=q
    transform[nobs:,n:]=np.eye(N)-1./N
    ui=q@b[:n,:n]@q.T+lam*.4*np.eye(nobs)
    cross=transform@c[:,:n]@q.T
    op=np.linalg.solve(ui,cross.T).T
    residual=transform@h@transform.T-op@cross.T
    residual=(residual+residual.T)*.5
    # Observation noise is applied only to the exterior, never the target.
    v=residual[:nobs,:nobs]+lam*np.eye(nobs)
    l=np.linalg.cholesky(v)
    w=np.linalg.solve(l,np.eye(nobs))
    r=residual[nobs:,:nobs]@w.T@w
    rem=op[nobs:]-r@op[:nobs]
    post=residual[nobs:,nobs:]-r@residual[:nobs,nobs:]
    prior=np.trace((transform@h@transform.T)[nobs:,nobs:])/N
    assert np.linalg.eigvalsh(post).min()>-1.e-7 and prior>0
    ld=2.*np.log(l.diagonal()).mean()
    def pad(m,d):
        return np.pad(m,((0,d-len(m)),(0,WIDTH-nobs)))
    amap=np.vstack([pad(w@op[:nobs],WIDTH),pad(rem,N)])
    dmap=np.vstack([pad(w,WIDTH),pad(r,N)])
    info=[nobs,ld,max(0.,np.trace(post)/N),prior,np.log(scale),
          *[float(name==s)for s in TAGS]]
    return np.stack((amap,dmap)),info


def library(regime):
    table=[]
    meta=[]
    raw=[]
    contrast=[]
    for g in GAPS:
        for z in design(g):
            x,q,d=observation(z)
            maps,info=zip(*(conditional(x,q,s,regime)for s in dictionary(regime)))
            raw.append(d.T)
            contrast.append(np.pad(q.T,((0,WIDTH-len(x)),(0,WIDTH-len(q)))))
            table.append(np.stack(maps).transpose(1,3,0,2).reshape(2,WIDTH,-1))
            meta.append(info)
    return tuple(torch.as_tensor(np.stack(k),dtype=torch.float32)for k in (raw,table,meta,contrast))


def power(x):
    return x.square().mean(-1,True)


class Pencil(nn.Module):
    def __init__(self,regime="main"):
        super().__init__()
        self.specs=tuple(dictionary(regime))
        for name,x in zip(("extract","maps","meta","contrast"),library(regime)):
            self.register_buffer(name,x,persistent=False)

    def forward(self,p,fit_slope=True):
        code=p[:,75].long()
        # Subtract a common datum before multiplication to protect small changes.
        v=p[:,:75]
        project=self.extract.index_select(0,code)
        a=torch.bmm((v-v[:,:1])[:,None],project[:,:,:WIDTH])
        readings=torch.bmm(v[:,None],project[:,:,WIDTH:]).reshape(len(p),2,WIDTH)
        # For the increment block difference the raw readings *first*.
        # This avoids summing large levels to obtain a tiny increment.
        difference=readings[:,:1]-readings[:,1:2]
        d=torch.bmm(difference,self.contrast.index_select(0,code))
        a=torch.cat((a[:,:1],d),1)
        info=self.meta.index_select(0,code)
        df=info[:,:,:1]
        norm=(a.square().sum(-1,True)/df[:,:1]).clamp_min(1.e-32).sqrt()
        u=(a/norm).reshape(-1,1,WIDTH)
        mats=self.maps.index_select(0,code).reshape(2*len(p),WIDTH,-1)
        xy=torch.bmm(u,mats).reshape(len(p),2,-1,WIDTH+N)
        x,d=xy.unbind(1)
        f,b=x.split((WIDTH,N),2)
        y,r=d.split((WIDTH,N),2)
        if not fit_slope:f,b=f*0.,b*0.
        xx=f.square().sum(-1,True)
        xy=(f*y).sum(-1,True)
        yy=y.square().sum(-1,True)
        # Rank-one update with a unit Gaussian prior on the unknown slope
        # in the standardized coordinates. Preserve its sign at deployment.
        inv=(1.+xx).reciprocal()
        slope=xy*inv
        unexplained=((y-slope*f).square().sum(-1,True)+slope.square())/df
        energy=unexplained.clamp_min(1.e-9)
        ld=info[:,:,1:2]+xx.log1p()/df
        evidence=-.5*(energy.log()+ld)
        prop=r+b*slope
        uncertainty=energy*(info[:,:,2:3]+power(b)*inv)
        explained=(xy*slope/yy.clamp_min(1.e-12)).clamp(0.,1.)
        attrs=torch.cat([info[:,:,4:],evidence,evidence-evidence.amax(1,True),
            energy.log(),explained,slope.abs().log1p(),(xx/df).log1p(),
            power(prop).log1p(),(uncertainty+1.e-9).log(),
            (info[:,:,2:3]/info[:,:,3:4]).clamp(0.,1.),power(b*slope).log1p()],2)
        return prop*norm[:,1:2],attrs,uncertainty.sqrt()*norm[:,1:2],slope,evidence
