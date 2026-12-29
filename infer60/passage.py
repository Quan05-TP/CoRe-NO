"""Joint transfer of measured field, candidate dynamics and signed response.

The paid block and target are jointly forecast from the pilot. The projection
onto the paid block is recomputed for each query and each possible purchase.
Spatial coordinates are in grid units, with no PDE, pitch or parameter input.
"""
import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.special import j0
from reach53.aperture import CORE,design
from .holdout import GAP

LENGTHS=(1.15,2.2,3.8,5.8,8.5,12.5,18.,26.,40.,70.)
FAMILIES=("Drift","Mixing","Heat","Disperse","Standing","Texture")
P=26
A=48
R=16
D=P+A
BATCH=128


def difference(n):
    # Nested orthonormal contrasts. The first 26 are independent of which
    # block will be purchased. The remaining 48 never change those entries.
    x=np.zeros((n-1,n))
    for i in range(1,n):
        x[i-1,:i]=1./np.sqrt(i*(i+1.))
        x[i-1,i]=-i*x[i-1,0]
    return x


def book():
    # A candidate is a distribution on an entire movie, not a scalar gain.
    for length in LENGTHS:
        for speed in (.035,.18,.65,1.5):
            for j in range(8):
                yield (0,length,speed,2*np.pi*j/8)
        for speed in (.015,.12,.45,1.1):
            yield (1,length,speed,0.)
        for rate in (.0008,.009,.055,.2,.64):
            yield (2,length,rate,0.)
        for rate in (.04,.35,1.2):
            yield (3,length,rate,0.)
        for rate in (.08,.45,1.5):
            yield (4,length,rate,0.)
        for rate in (.0001,.002,.04,.4):
            yield (5,length,rate,0.)


SPECS=tuple(book())


def matrices(g,a):
    plan=design(g)[a]
    hidden=np.array([(x,y,t)for t in (-1,0)for x,y in CORE])
    sites=np.vstack((plan,hidden)).astype(float)
    # Apply the very same contrast to target means and covariances.
    h=np.zeros((D+R,len(sites)))
    h[:D,:75]=difference(75)
    h[D:,75:]=np.column_stack((-np.eye(R),np.eye(R)))
    return sites,h


def covariances(coords):
    x,y,t=coords.T
    dx=x[:,None]-x
    dy=y[:,None]-y
    dt=t[:,None]-t
    t2=(t[:,None]+t+8.)
    r2=dx*dx+dy*dy
    norm=r2**.5
    # A positive length-scale mixture of compact and smooth covariances.
    for family,length,speed,angle in SPECS:
        s=r2/(length*length)
        if family==0:
            # Unknown frozen-flow direction with a weak independent residual.
            u=(dx/length-dt*speed*np.cos(angle))
            v=(dy/length-dt*speed*np.sin(angle))
            z=.995*np.exp(-.5*(u*u+v*v))+.005*np.exp(-.5*s-.25*speed**2*dt**2)
        elif family==1:
            # Random Gaussian displacement. Integrate over velocities.
            b=1.+(speed*dt)**2
            z=np.exp(-.5*s/b)/b
        elif family==2:
            # Nonstationary heat semigroup, evolving from the earliest tick.
            b=1.+speed*t2
            z=np.exp(-.5*s/b)/b
        elif family in (3,4):
            z=0.
            for k,w in ((.54,.22),(1.,.52),(1.62,.26)):
                omega=speed*(k**2 if family==3 else k)
                z=z+w*j0(k*norm/length)*np.cos(dt*omega)
        elif family==5:
            # Static texture and less regular moving fluctuations.
            u=(3.*s)**.5
            z=.7*np.exp(-.5*s)+.3*(1.+u)*np.exp(-u-speed*np.abs(dt))
        else:raise AssertionError(family)
        # Common, weak instrument floor. Include it ONLY at observations.
        z[np.arange(75),np.arange(75)]+=3.e-8
        yield z


def prepare(g,a):
    pts,h=matrices(g,a)
    blocks=[]
    for z in covariances(pts):
        v=h@z@h.T
        blocks.append((v+v.T)*.5)
    v=np.stack(blocks)
    return v


def factor(v,n):
    # Gaussian conditional T|X. Return exact conditional means as maps
    # and covariance, in double precision, even when rates are tiny.
    m=v[:,:n,:n]
    L=np.linalg.cholesky(m)
    W=np.stack([solve_triangular(x,np.eye(n),lower=True,check_finite=False) for x in L])
    LD=2.*np.log(L.diagonal(axis1=1,axis2=2)).sum(1)
    j=v[:,n:,:n]@W.transpose(0,2,1)
    mean=j@W
    residual=v[:,n:,n:]-j@j.transpose(0,2,1)
    return W,LD,mean,(residual+residual.transpose(0,2,1))*.5


def centered(a):return a-a.mean(-1,True)


def norm(x):return x.square().mean(-1).clamp_min(1.e-30).sqrt()


def spread(c):
    return (c.diagonal(dim1=-2,dim2=-1).mean(-1)-c.mean(dim=(-1,-2))).clamp_min(0.)


def prior():
    # Assign each model family equal mass. Each resolution has equal mass.
    family=np.array([spec[0]for spec in SPECS])
    return 1./np.bincount(family)[family]/len(FAMILIES)


def tt(a,device):return torch.as_tensor(a,dtype=torch.double,device=device).contiguous()


class Bank:
    def __init__(self,raw,n,device):
        self.device=device
        self.n=n
        w,ld,z,r=factor(raw,n)
        self.precision=tt(w.reshape(-1,n).T,device)
        self.logdet=tt(ld,device)
        self.map=tt(z.reshape(-1,n).T,device)
        self.post=tt(r,device)
        self.logprior=tt(np.log(prior()),device)
        self.transform=tt(difference(n+1).T,device)
        self.idx=torch.tensor([s[0] for s in SPECS],device=device)
        self.count=len(SPECS)

    def infer(self,x,temperature=1.):
        assert x.ndim==2 and x.size(1)==self.n+1
        b=len(x)
        s=(x.double()-x[:,:1].double())@self.transform
        q=(s@self.precision).view(b,self.count,self.n).square().sum(2).clamp_min(1.e-50)
        ell=-.5*(self.logdet+self.n*q.log())
        prob=(self.logprior+temperature*ell).softmax(1)
        scale=q/(self.n-2)
        mu=(s@self.map).view(b,self.count,-1)
        return prob,scale,mu,ell


def center_moments(p,scale,mu,r):
    mean=(p[...,None]*mu).sum(1)
    dist=mu-mean[:,None]
    # Model uncertainty includes conditional cross-covariance even when the
    # model labels agree about the expectation of the paid readings.
    n=mu.size(-1)
    within=((p*scale)@r.flatten(1)).view(-1,n,n)
    between=(dist.transpose(1,2)*p[:,None])@dist
    return mean,within,between


def reduction(cov,mean):
    v=cov[:,:A,:A]
    b=cov[:,A:,:A]
    diag=v.diagonal(dim1=1,dim2=2)
    ridge=diag.mean(1).clamp_min(1.e-45)*1.e-10
    v=v+torch.diag_embed(ridge[:,None].expand_as(diag))
    # Every returned matrix maps ONLY the selected innovation to the target.
    L=torch.linalg.cholesky(v)
    h=torch.cholesky_solve(b.transpose(1,2).contiguous(),L).transpose(1,2)
    post=cov[:,A:,A:]-h@b.transpose(1,2)
    return h,spread(post),spread(cov[:,A:,A:])

def states(g,a,device="cpu"):
    v=prepare(g,a)
    return Bank(v,P,device),Bank(v,D,device)


def plan(pilot,view,full):
    """Only the 27 pilot values are accepted here, no realizations."""
    p,s,m,ell=view.infer(pilot)
    mu,within,between=center_moments(p,s,m,view.post)
    H,post,pre=reduction(within+between,mu)
    _,no_between,_=reduction(within,mu)
    # Before spending, a model-aware genie reveals the latent class
    # after spending. Conditioning reduces its risk in closed form.
    genie=(p*s*spread(full.post)).sum(-1)
    assert (post+pre*1.e-6>=genie).all()
    # Information gained about the latent label may have no target value.
    power=between[:,:A,:A].diagonal(dim1=1,dim2=2).sum(1)
    width=within[:,:A,:A].diagonal(dim1=1,dim2=2).sum(1)
    ignore=power/width.clamp_min(1.e-40)
    return torch.stack((post,genie,no_between,-ignore,pre),1),H,mu


def estimate(x,view,full):
    """Candidate velocities are refitted on one paid record, never pooled."""
    stats,h,mu0=plan(x[:,:27],view,full)
    contrast=(x.double()-x[:,:1].double())@full.transform
    instant=mu0[:,A:]+(h@(contrast[:,P:]-mu0[:,:A])[:,:,None]).squeeze(-1)
    p,s,m,ell=full.infer(x)
    mu,W,B=center_moments(p,s,m,full.post)
    scale=spread(W+B)
    # Norm-risk quadrature surrogate. Solve a weighted spatial median of
    # conditional means with candidate-specific variance inside the root.
    var=s*spread(full.post)
    centered_mu=centered(m)
    z=centered(mu)
    for _ in range(9):
        d=(centered_mu-z[:,None]).square().mean(-1)+var
        weight=p*d.clamp_min(1.e-50).rsqrt()
        z=((weight/weight.sum(1,True))[...,None]*centered_mu).sum(1)
    soft=full.infer(x,.35)[0]
    warm=(soft[...,None]*m).sum(1)
    weight=(ell+full.logprior).argmax(1)
    mode=m[torch.arange(len(x),device=x.device),weight]
    # Predict the largest norm gain guaranteed by the assumed posterior
    # second moment when a deterministic fallback is available.
    family=torch.stack([p[:,full.idx==i].sum(1)for i in range(len(FAMILIES))],1)
    lower=(p*norm(centered_mu-z[:,None])).sum(1)
    upper=(p*((centered_mu-z[:,None]).square().mean(-1)+var).sqrt()).sum(1)
    return dict(center=z,spatial=centered(mu),target=mu,linear=instant,mode=mode,
        lower=lower,upper=upper,
        warm=warm,scale=scale,within=spread(W),between=spread(B),law=family,
        concentration=p.square().sum(1),before=stats[:,4],after=stats[:,0],
        best=stats[:,1])


def projection(spatial,center,radius):
    # Project an arbitrary center prediction on a ball of conditional means.
    # If the true value lies in that ball the error cannot increase.
    delta=spatial-center
    ratio=(radius/norm(delta)).clamp_max(1.)
    return center+delta*ratio[:,None]


def projection_amount(pred,value):
    # A posterior expected-risk certificate for changing a base prediction.
    dist=norm(pred-value["spatial"])
    deviation=value["scale"].clamp_min(0.).sqrt()
    return dist,deviation


def test(device="cpu"):
    from reach53.budget import configure
    configure()
    for a in range(6):
        first,second=states(GAP,a,device)
        rng=np.random.default_rng(701112+a)
        x=tt(rng.normal(size=(18,75))*.6,device)
        if a==0: x[0]=2.
        r=estimate(x,first,second)
        y=estimate(-3*x+1.5,first,second)
        u,h,m=plan(x[:,:27],first,second)
        l=0
        # Schur complement associativity under one component.
        cov=first.post[l]
        H=torch.linalg.solve(cov[:A,:A],cov[:A,A:]).T
        residual=cov[A:,A:]-H@cov[:A,A:]
        torch.testing.assert_close(residual,second.post[l])
        z=x@second.transform
        small=first.infer(x[:,:27])[2][:,l]
        large=second.infer(x)[2][:,l]
        torch.testing.assert_close(large,small[:,A:]+(z[:,P:]-small[:,:A])@H.T)
        # Pre-purchase risk is invariant across all possible schedules.
        shared=tt(np.random.default_rng(510).normal(size=(16,27)),device)
        common=plan(shared,first,second)[0][:,4]
        if a==0:last=common.clone()
        else:torch.testing.assert_close(last,common,rtol=3.e-7,atol=1.e-10)
        for k in r:
            assert torch.isfinite(r[k]).all(),k
        for k in ("center","linear","warm","target","mode"):
            torch.testing.assert_close(-3*r[k],y[k],atol=1.e-7,rtol=1.e-6)
        assert (u[:,4]+1.e-10>=u[:,0]).all()
        # The observation rule must be invariant to scale and level.
        v2=plan(-2*shared+3,first,second)[0]
        v1=plan(shared,first,second)[0]
        torch.testing.assert_close(v2[:,:3],4*v1[:,:3])
        print("law",a,len(SPECS),u[:,0].mean().item(),flush=True)
    print("passage tests pass",flush=True)


if __name__=="__main__":test()
