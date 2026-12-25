"""A moving heat anomaly and a stationary, unknown vertical profile.

Within each altitude remove the horizontal mean of time-averaged
measurements. The resulting contrast annihilates *any* background
profile, including a discontinuous lid. These extra contrasts are
orthogonal to all measured temporal differences. A single latent
anomaly must explain both contrasts and time differences, including
the inferred propagation through the missing region.
"""
import torch
import numpy as np
from . import current
from inverse29.physics import geometry


def project(mode):
    s=geometry(mode)[:75]
    locations,match=np.unique(s[:,:2],axis=0,return_inverse=True)
    means=np.eye(len(locations))[match.ravel()].T
    means/=means.sum(1,keepdims=True)
    b=[]
    for j in np.unique(locations[:,1]):
        same=means[locations[:,1]==j]
        delta=same[1:]-same[:1]
        q,r=np.linalg.qr(delta.T,mode="reduced")
        b.append(q.T)
    p=np.concatenate(b)
    assert np.max(np.abs(p@p.T-np.eye(len(p))))<1.e-10
    assert np.max(np.abs(p@np.eye(20)[s[:,1].astype(int)]))<1.e-10
    return p


def draw(n,device):
    base=current.draw(n,device)
    base[:,0]=0.
    # Nuisance scales for unresolved spatial texture. They need not
    # shrink with the measurement interval.
    more=torch.quasirandom.SobolEngine(5,scramble=True,seed=1397287).draw(n,dtype=torch.float64).to(device)
    return torch.cat([base,more],1)


def build(mode,n,device):
    v,op=current.graph(mode)
    a=geometry(mode).copy()
    v=v.copy()
    a[:,:2]-=9.5
    v[:,:2]-=9.5
    contrast=project(mode)
    assert np.max(np.abs(contrast@op.T))<1.e-10
    # A small independent tendency component permits model discrepancy.
    delta=np.linalg.solve(np.linalg.cholesky(op@op.T+.04*np.eye(len(op))),np.eye(len(op)))
    grid=torch.as_tensor(a,device=device,dtype=torch.double)
    diff=torch.as_tensor(v,device=device,dtype=torch.double)
    record=torch.as_tensor(np.vstack((delta@op,contrast)).T.copy(),device=device)
    lift=torch.as_tensor(delta.T.copy(),device=device)
    aux=torch.as_tensor(contrast.T.copy(),device=device)
    return draw(n,device),grid,diff,record,lift,aux


def design(q,grid,diff,lift,aux):
    p=q[:,:14]
    step=p[:,7:8]
    change=current.columns(p,diff,"Full")
    z=change[:,:,:55]@lift
    cap,tail,skirt,drift1,drift2=current.shape(p,grid[:75],1.,"Full")
    zero=torch.zeros_like(cap)
    old=cap+.60*tail
    y=grid[:75,1]
    x=grid[:75,0]
    ratio=(q[:,14:15]*.24+.036)
    o=(q[:,15:16]-.5)*1.1
    # Two unknown texture components support background variation.
    ph=(.61*x+.53*y+o*y)
    signal=torch.stack([old,.19*tail,.23*skirt,zero,zero,zero,zero,
                        ratio*ph.sin(),ratio*ph.cos()],1)
    h=signal@aux
    wt=.003*66.**q[:,16:17]
    sd=.12*p[:,11:12]
    # Relative noise in the time average and the increments depends
    # on the latent clock. This determinant matters for model evidence.
    # Both likelihoods share exactly one free overall temperature scale.
    r=step*sd
    j=(r/wt).clamp(.0001,48.)
    mat=torch.cat([z,h*(j/step)[:,None]],2)
    m=z.size(1)
    eye=torch.eye(m,device=z.device)[None]
    L=torch.linalg.cholesky(mat@mat.transpose(1,2)+eye*sd[:,:,None].square())
    U=torch.linalg.solve_triangular(L,eye.expand_as(L),upper=False)
    hdim=h.size(-1)
    W=U@mat
    W[:,:,55:]*=j[:,None]
    gain=U@change[:,:,55:]
    logs=2.*L.diagonal(dim1=1,dim2=2).log().sum(1)-2.*m*sd[:,0].log()-2.*hdim*j[:,0].log()
    return W,gain,logs,j[:,0].square()


def init(mode,n,device):
    p,grid,diff,record,lift,aux=build(mode,n,device)
    terms=[design(u,grid,diff,lift,aux)for u in p.split(1024)]
    proj,mu,logs,rate=[torch.cat(v)for v in zip(*terms)]
    return record,proj.flatten(0,1).T.contiguous(),mu,logs,rate,p


def posterior(x,bank,temperatures=(.45,)):
    record,P,H,d,j,q=bank
    z=(x.double()-x.double()[:,:1])@record
    scale=z.norm(dim=1,keepdim=True).clamp_min(1.e-20)
    t=z/scale
    y=(t@P).view(len(x),len(q),-1)
    width=(t[:,:55].square().sum(1,keepdim=True)+t[:,55:].square().sum(1,keepdim=True)*j)
    d2=y.square().sum(2)
    res=(width-d2).clamp_min(1.e-20)
    ll=-.5*(d[None]+t.shape[-1]*res.log())
    v=[]
    for tau in temperatures:
        mass=torch.softmax(tau*ll,1)
        mean=((y*mass[:,:,None]).flatten(1)@H.flatten(0,1))*scale
        v.append(mean)
    return torch.stack(v,1),torch.stack([mass.square().sum(1),(mass*q[:,7]).sum(1),
                          (mass*q[:,1]).sum(1),(mass*res/width.clamp_min(1.e-30)).sum(1)],1)
