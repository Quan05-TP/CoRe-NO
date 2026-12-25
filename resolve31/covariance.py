"""Multiscale conditional covariance of changes across a sensor gap.

The memory contains independent simulations, never a queried state.
Normalize by a scalar inferred from the two exterior time series. For
each query use a descriptor invariant to the signs of the contrasts
to weight source rows. Pool reflected covariance, regularize the
measured modes and apply the resulting map to the *query* increments.
The reduction in variance resolved on each spatial mode can be compared
directly to the residual conditional variance in that same mode.
"""
import math
import torch
from . import atlas,boundary
from .learn import MODE
from escape30.laws import rms,cosine,bound


def geometry(device):
    refl,reverse,delta=atlas.transforms(device)
    lookup={int(k):j for j,k in enumerate(delta[0].tolist())}
    flip=torch.tensor([lookup[int(i)]for i in refl[delta[0]].tolist()],device=device)
    assert torch.equal(delta[:,flip],refl[delta])
    idx=boundary.layout(MODE)[0].to(device)
    n=4
    k=torch.arange(n,device=device,dtype=torch.double)
    q=(math.pi*k[:,None]*(.5+k[None])/n).cos()
    q=q/q.norm(dim=1,keepdim=True)
    basis=torch.kron(q,q)
    return refl,reverse,delta,flip,idx,basis


def norm(v):
    return rms(v.flatten(1))


def ratio(q,d):
    return norm(q-q.mean(d,keepdim=True))/norm(q)


def signature(x,grid):
    _,__,ix,flip,idx,_=grid
    v=x[:,:72].double()
    v=v-v.mean(1,keepdim=True)
    d=v.index_select(1,ix[0])-v.index_select(1,ix[1])
    z=v[:,idx]
    u=torch.diff(z,dim=-1)
    def joint(v):
        return torch.cat([ratio(v,j)for j in (1,2,3)]+[
           norm(torch.diff(v,dim=3))/norm(v),
           norm(v.mean((2,3)))/norm(v),
           norm(v.flatten(3).square().mean(3).sqrt().diff(dim=1))/norm(v)],1)
    rate=rms(d)
    level=rms(v)
    dt=(rate/level).clamp(1.e-5,4.).log()
    smooth=norm(torch.diff(u,dim=-1))/norm(u)
    last=norm(u[...,-1])/norm(u)
    accel=norm(u[...,0]+u[...,2]-2.*u[...,1])/norm(u)
    link=cosine(u[...,:2].flatten(1),u[...,1:].flatten(1))
    gap=(z[:,0].mean((1,2,3))-z[:,1].mean((1,2,3))).abs()[:,None]/level
    side=rms(d[:,4:8])/rate
    a=torch.cat([joint(z),joint(u)],1)
    b=torch.cat([.56*dt,1.25*smooth,.45*last,.5*accel,link,gap,.45*side],1)
    feat=torch.cat([a,b],1).clamp(-8.,8.)
    return feat,d/rate,rate


def make(x,y,device=None):
    grid=geometry(x.device)
    feat,d,r=signature(x,grid)
    z=bound(y.double()/r,d.new_tensor(4.))
    return grid,feat,d,z


def ridge(bank,x,count=512,t=.46,noise=.13,variant="Adaptive"):
    grid,features,rows,target=bank
    f,d,r=signature(x,grid)
    if variant=="Clock":
        f=f[:,12:]
        features=features[:,12:]
    a=f.square().sum(1,keepdim=True)+features.square().sum(1)[None]-2.*f@features.T
    val,idx=a.topk(min(count,features.size(0)),largest=False)
    spread=(val[:,53:54]-val[:,:1]).clamp_min(0.)
    w=(-.5*val/(t**2+.15*spread)).softmax(1)
    _,flip_y,_,flip_x,_,basis=grid
    joint=torch.cat([rows[idx],target[idx]],2)
    flip=torch.cat([flip_x,52+flip_y])
    g=(joint.transpose(1,2)*w[:,None])@joint
    g=.5*(g+g.index_select(1,flip).index_select(2,flip))
    # Scale the sensor regularizer when few source states are present.
    conc=w.square().sum(1,keepdim=True)
    var=noise*(1.+18.*conc)
    cov=g[:,:52,:52]+torch.eye(52,device=x.device)[None]*var[:,:,None]
    L=torch.linalg.cholesky(cov)
    txy=torch.cholesky_solve(g[:,:52,52:],L)
    p=(d[:,None]@txy)[:,0]
    G=g[:,52:,52:]
    red=g[:,52:,:52]@txy
    def bands(M):
        return (basis@M@basis.T).diagonal(dim1=1,dim2=2).clamp_min(1.e-16)
    total,resolved=bands(G),bands(red)
    cert=(resolved/total).clamp(0.,1.)
    q=(p@basis.T)
    parts=torch.stack((p,(q*cert)@basis,(q*cert.sqrt())@basis),1)
    residual=(total-resolved).clamp_min(0.)
    frac=resolved.sum(1,keepdim=True)/total.sum(1,keepdim=True)
    note=torch.cat([frac,cert[:,:1],cert[:,1:].mean(1,keepdim=True),val[:,:1],conc,
                    rms(p),residual.mean(1,keepdim=True).sqrt(),
                    rms(q*cert.sqrt()),rms(q*cert)],1)
    return torch.cat((parts.flatten(1)*r,note),1)


def collect(x,bank,batch=128,**opts):
    return torch.cat([ridge(bank,u,**opts)for u in x.split(batch)])
