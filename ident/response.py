"""Recoverable increments in orthogonal response bands.

Operators are estimated on sources only. Exterior distances, spatial
increments and all tuning targets are refitted in independent object folds.
"""
import math
from dataclasses import dataclass
import torch

from .classical import _coords, _layout, _observed, _harmonic, _distance, _gp

ARMS=("Resolve","Single","NoScreen","NoSpace","Uniform")
REG=(.0001,.003,.03,.3,3.)


def basis(device):
    k=torch.arange(10,device=device,dtype=torch.float64)
    m=torch.cos(math.pi*(k[:,None]+.5)*k[None]/10)*math.sqrt(.2)
    m[:,0]/=math.sqrt(2.)
    freq=torch.maximum(k[:,None],k[None]).flatten()
    return torch.kron(m,m),torch.bucketize(freq,k.new_tensor([0,1,3,6]))


def _center(x):
    return x-x.mean(0,True)


def families(x,y,ids,mid,mode):
    """Candidates map observed anomalies to center anomalies."""
    d=x.shape[1]
    pos=_coords(ids).double()
    allpos=_coords(torch.cat((ids,mid))).double()
    ds=_distance(allpos,allpos).clamp_min(0.).sqrt()
    h=_harmonic(ids,mid)
    k=x.T@x/len(x)
    j=x.T@y/len(x)
    power=k.diagonal().mean().clamp_min(1.e-12)
    eye=torch.eye(d,device=x.device,dtype=x.dtype)
    yield h,None,0.
    yield j*0.,None,0.
    # Stationary / local plus empirical covariance shrinkage. Local
    # cross-covariance is damped at exactly the same rate as the Gram.
    kg,jg=_gp(x,y,ids,mid)
    banks=[(k,j)]
    if mode!="NoSpace":
        for t in (.1,.5,.95,1.):
            banks.append(((1.-t)*k+t*kg,(1.-t)*j+t*jg))
        for width in (2.,6.,14.):
            window=torch.exp(-.5*(ds/width).square())
            banks.append((k*window[:d,:d],j*window[:d,d:]))
        # A screened geometry prior is added to the joint empirical Gram.
        for length in (1.,3.,10.):
            q=math.sqrt(3.)*ds/length
            s=power*(1.+q)*torch.exp(-q)
            banks.append((k+.1*s[:d,:d],j+.1*s[:d,d:]))
    if mode!="NoSpace":
        # Exchange of signal among adjacent cells is encoded by a graph
        # resolvent with a range learned from the source fold alone.
        full=torch.arange(400,device=x.device)
        grid=_coords(full).double()
        adj=(_distance(grid,grid)==1.).double()
        lap=adj.sum(1).diag()-adj
        joint=torch.cat((ids,mid))
        eye400=torch.eye(400,dtype=x.dtype,device=x.device)
        for rate in (.04,.5):
            inverse=torch.linalg.inv(lap+rate*eye400)
            for prior in (inverse,inverse@inverse):
                p=prior[joint][:,joint]
                p=p*power/p.diagonal().mean()
                for weight in (.02,.5):
                    banks.append((k+weight*p[:d,:d],j+weight*p[:d,d:]))
        for a in (.01,.1,1.):
            # Conditional moment on the innovation unexplained by
            # harmonic continuation, with an exterior ridge term.
            banks.append((k+a*power*eye,j+a*power*h))
    reg=x.new_tensor(REG)
    mat=torch.stack([a for a,b in banks])
    rhs=torch.stack([b for a,b in banks])
    solve=torch.linalg.cholesky_ex(mat[:,None]+(power*reg)[None,:,None,None]*eye)
    if solve.info.any():
        raise ArithmeticError("nonpositive spatial gram")
    coefs=torch.cholesky_solve(rhs[:,None].expand(-1,len(REG),-1,-1),solve.L)
    for coef in coefs.flatten(0,1):
        yield coef,None,0.
    # Direct conditional kernels on values and on exterior increments.
    edge=torch.exp(-_distance(pos,pos)/5.)
    edge=edge/edge.sum(1,True)
    for metric in (eye,eye-edge):
        xm=x@metric
        dist=_distance(xm,xm)
        ref=dist.median().clamp_min(1.e-14)
        for width in (.0625,.5,2.):
            gamma=width/ref
            p=torch.exp(-dist*gamma)
            e=torch.eye(len(x),device=x.device,dtype=x.dtype)
            a=torch.linalg.cholesky(p[None]+reg[:4,None,None]*e)
            intercept=x.new_ones((len(x),1))
            b=torch.cholesky_solve(torch.cat((y,intercept),1)[None].expand(4,-1,-1),a)
            for s in b:
                # Kernel GLS intercept enforces invariance to target offsets.
                off=s[:,:-1].sum(0)/s[:,-1].sum().clamp_min(1.e-10)
                yield s[:,:-1]-s[:, -1:]*off,(metric,gamma,xm),off


def _eval(params,x):
    last,gram=None,None
    for coef,info,offset in params:
        if info is None:
            yield x@coef
        else:
            if last is not info[1]:
                gram=torch.exp(-info[1]*_distance(x@info[0],info[2]))
                last=info[1]
            yield gram@coef+offset


def library(x,y,z,ids,mid,arm):
    mx=x.mean(0,True)
    return torch.stack(list(_eval(families(x-mx,_center(y),ids,mid,arm),z-mx)))+y.mean(0,True)


def weights(oof,y,modes,bands,arm):
    """Out-of-fold risk in a block, with nonnegative constrained weights."""
    if arm=="Single":
        winner=(oof-y).square().mean(2).sqrt().mean(1).argmin()
        return torch.nn.functional.one_hot(winner,len(oof)).double()[None].expand(100,-1)
    if arm=="Uniform":
        bands=bands*0
    resid=(oof-y)@modes
    energy=y.square().mean(1).sqrt()
    norm=energy.clamp_min(.25*energy.mean()).clamp_min(1.e-10)
    w=y.new_zeros(100,len(oof))
    for band in bands.unique():
        keep=bands==band
        e=resid[:,:,keep]/norm[None,:,None].sqrt()
        flat=e.flatten(1)
        cov=flat@flat.T/flat.size(1)
        risk=cov.diagonal()
        # Sequential convex aggregation along exact minimum-risk segments.
        # This uses an independent estimate of the agreement of errors.
        best=risk.argmin()
        alpha=torch.nn.functional.one_hot(best,len(oof)).double()
        if arm=="NoScreen":
            w[keep]=alpha
            continue
        for i in range(24):
            cross=cov@alpha
            current=alpha@cross
            step=((current-cross)/(current+risk-2*cross).clamp_min(1.e-16)).clamp(0.,1.)
            merit=(current-cross)*step
            choice=merit.argmax()
            alpha=alpha*(1.-step[choice])
            alpha[choice]+=step[choice]
        w[keep]=alpha
    return w


@dataclass
class Estimate:
    ids: torch.Tensor
    mask: torch.Tensor
    avg: torch.Tensor
    transform: torch.Tensor
    coef: torch.Tensor
    constant: torch.Tensor
    kernels: list
    params: int

    @torch.no_grad()
    def predict(self,x):
        if not torch.equal(x[:,1:],self.mask.expand(len(x),-1,-1,-1)):
            raise ValueError("test mask differs")
        z=_observed(x,self.ids)-self.avg
        r=z@self.coef+self.constant
        for metric,gamma,xm,c in self.kernels:
            r+=torch.exp(-gamma*_distance(z@metric,xm))@c
        return (r@self.transform.T).float()


@torch.no_grad()
def fit(arm,x,y,seed,split=None):
    if arm not in ARMS:
        raise ValueError(arm)
    ids,mid=_layout(x)
    z=_observed(x,ids)
    y=y.double()
    modes,bands=basis(x.device)
    if split is None:
        split=torch.randperm(len(x),generator=torch.Generator().manual_seed(seed)).to(x.device)%4
    elif split.shape!=(len(x),) or set(split.tolist())!={0,1,2,3}:
        raise ValueError('expected four source folds')
    assembled=[]
    order=[]
    for i in range(4):
        val=split==i
        assembled.append(library(z[~val],y[~val],z[val],ids,mid,arm))
        order.append(torch.where(val)[0])
    oof=torch.cat(assembled,1)[:,torch.cat(order).argsort()]
    w=weights(oof,y,modes,bands,arm)
    coef=y.new_zeros(len(ids),100)
    constant=y.mean(0)@modes
    kernels=[]
    for j,(c,info,off) in enumerate(families(_center(z),_center(y),ids,mid,arm)):
        if not w[:,j].any():
            continue
        h=(c@modes)*w[:,j]
        if info is None:
            coef+=h
        else:
            kernels.append((*info,h))
            constant+=(off@modes)*w[:,j]
    count=coef.numel()+constant.numel()+len(ids)+sum(v.numel() for k in kernels for v in k)
    return Estimate(ids,x[0,1:].clone(),z.mean(0,True),modes,coef,constant,kernels,count)
