"""Fit time-ordered response directions inside *training* trajectories.

A later trace contains old readings as well as innovations. Learning
the response to each part separately avoids giving the second trace
credit for dynamics already visible in the first. The earlier trace
does not need to be available when deploying the single-window model.
"""
import numpy as np
import torch
from ..h15.source import norm,rms
from ..h15 import orbit


def coordinates(plan):
    # Remove exactly one constant from a trace, independently per origin.
    a=np.eye(75)-1./75
    p=np.linalg.qr(a[:,:-1])[0]
    ix=np.array([(i,int(x),int(y),int(t))for i,(x,y,t)in enumerate(plan)])
    prior={(x,y,t):i for i,x,y,t in ix}
    same=[(j,prior[(x,y,t+1)])for j,x,y,t in ix if (x,y,t+1)in prior]
    old,new=zip(*[(i,j)for j,i in same])
    # Offset between the two traces can be observed at any common node.
    return torch.tensor(p,dtype=torch.float64),tuple(old),tuple(new)


def ridge(g,reg):
    a=g.diagonal(dim1=-1,dim2=-2).mean(-1).clamp_min(1.e-7)
    I=torch.eye(g.shape[-1],dtype=g.dtype,device=g.device)
    return g+I*(reg*a)[...,None,None]


def conditioned(C):
    # O is an omitted trace, X the delivered one, T their common targets.
    # Learn X_parallel and its complement from X by conditional expectation.
    oo,ox,xx=C[:74,:74],C[:74,74:148],C[74:148,74:148]
    ot,xt=C[:74,148:],C[74:148,148:]
    O=torch.linalg.solve(ridge(oo,.005),ot)
    H=torch.linalg.solve(ridge(xx,.005),torch.cat((ox.T,xt),1))
    parallel=H[:,:74]@O
    full=H[:,74:]
    novel=full-parallel
    # X residual relative to an omitted view has small leverage when
    # X and the estimated older trace give the very same information.
    D=torch.linalg.solve(ridge(oo,.005),ox)
    known=H[:,:74]@D
    return full,parallel,novel,known


def components(x,y):
    # Use a common exterior scale for the two origins, and an additional
    # bounded response to limit training leverage of near-silent examples.
    z,s=norm(x)
    pair=s.view(-1,2).amax(1,keepdim=True).repeat_interleave(2,0)
    a=(x-x.mean(1,keepdim=True))/pair
    t=y/pair
    y=t/(.14+rms(t))
    return a,y


def blocks(plan,src):
    x,h=src
    q,old,new=coordinates(plan)
    # Empty numerical priors are allowed only when reconstructing a
    # sealed checkpoint, or if this regime has endpoint labels alone.
    t=h.view(-1,5,100)
    a,y=components(x,t.flatten(1))
    prior,seen=a[::2],a[1::2]
    c=y.view(-1,5,100)
    if not torch.equal(t[::2,2:],t[1::2,1:4]):raise ValueError("mismatched views")
    # For a later origin, the three common changes are at -1.5, -.5, +.5.
    # The next forecast is entirely after both viewpoints. It is never an
    # input. Include every one of the five columns to learn their transport.
    g=torch.zeros(648,648,dtype=torch.float64,device=x.device)
    q=q.to(x.device)
    for i,j,b in zip(prior.split(8192),seen.split(8192),c[1::2].split(8192)):
        z=torch.cat([i@q.float(),j@q.float(),b.flatten(1)],1)
        g+=(z.T@z).double()/len(prior)
    return g


def right_subspace(C,r,kind):
    # Rank ordered by the portion of signed response revealed or
    # reinterpreted by the second window, across all forecast depths.
    full,early,late,known=conditioned(C)
    G=C[74:148,74:148]
    innovation=late.T@ridge(G,.005)@late
    common=early.T@ridge(G,.005)@early
    # There are at most 148 distinct right directions at this point.
    M=innovation+.42*common
    if kind=="Variance":M=C[148:,148:]
    if kind=="Single":M=full.T@ridge(G,.005)@full
    e,V=torch.linalg.eigh((M+M.T)*.5)
    V=V.flip(1)[:,:r]
    # Fix the sign for diagnostics, preserve the original spectrum.
    sign=V.gather(0,V.abs().argmax(0,keepdim=True)).sign()
    return V*sign,e.flip(0)[:r],early,late,known


@torch.no_grad()
def summary(data,plan,k=96,kind="Joint"):
    aux=data.get("aux",{})
    if not aux:
        return dict(dictionary=torch.eye(500)[:k],project=torch.zeros(75,2*k),
                    known=torch.zeros(75,75),spectrum=torch.zeros(k))
    Q=coordinates(plan)[0]
    sums=[]
    for i,h in aux.items():
        x,_=data["fit"][i]
        sums.append(blocks(plan,(x,h)))
    C=torch.stack(sums,0).mean(0)
    # Small dense eigendecomposition on the CPU, included in the cap.
    V,lam,early,late,known=right_subspace(C.cpu(),k,kind)
    project=Q@torch.cat([early@V,late@V],1)
    return dict(dictionary=V.T.float(),project=project.float(),known=(Q@known@Q.T).float(),
                spectrum=lam.float())
