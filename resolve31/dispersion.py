"""Support tests and response inference for unknown linear propagation.

A proposal is a dispersion law, a spectrum and one spatial length.
Proposals are fixed for each run of the development tests. Each proposed law
renders all observed coordinates and the central increment jointly.
Both power and arbitrary constant offset are nuisance parameters.
"""
import math
import numpy as np
import torch
from continuum25 import intake as I


def grid(mode):
    u=I.sites()[I.arrays()[mode]].astype(float)
    i,j=np.mgrid[8:12,8:12]
    goal=np.stack((i.ravel(),j.ravel(),np.ones(16)),1)
    return u,np.vstack([goal,goal+[0.,0.,1.]])


def proposals():
    # An annular truncation is varied independently of dispersion.
    for radius in (2,3,4,6,9):
        for length in (20.,26.):
            for velocity in np.geomspace(.27,3.25,25):
                yield "wave",radius,length,velocity,0.,0.
            for velocity in (.26,.51,.94,1.49):
                for angle in np.arange(12)*(math.pi/6.):
                    for diffuse in (.013,.065):
                        yield "drift",radius,length,velocity*math.cos(angle),velocity*math.sin(angle),diffuse


def matrix(h,z,key):
    law,r,L,a,b,d=key
    i,j=np.mgrid[-r:r+1,-r:r+1]
    t=((i>0)|((i==0)&(j>0))) & (i*i+j*j<=r*r)
    k=(2.*math.pi/L)*np.stack([i[t],j[t]],1)
    p=(k*k).sum(1)
    v=np.concatenate([h,z])
    phase=v[:,:2]@k.T
    tau=v[:,2:]
    w=(.4+p)**(-.78)
    if law=="wave":
        shift=a*tau*np.sqrt(p)
        val=np.exp(1j*np.concatenate([phase+shift,phase-shift],1))*np.tile(w,2)
    elif law=="drift":
        shift=tau*(k@np.array([a,b]))
        val=np.exp(1j*(phase-shift)-(tau+4.)*d*p)*w
    else:
        raise ValueError(law)
    frame=np.concatenate([val.real,val.imag],1)
    x=frame[:len(h)]
    y=frame[-16:]-frame[-32:-16]
    scale=np.sqrt(np.sum(x*x)/len(h))
    return x/scale,y/scale


def blocks(mode,noise,select):
    h,z=grid(mode)
    # Eliminate the unknown scalar datum with one offset-only direction.
    n=len(h)
    Q=np.linalg.qr(np.column_stack([np.ones(n),np.eye(n)[:,:-1]]))[0][:,1:]
    # Cross-predict entire held-out flanks. No random temporal leakage.
    labels=np.where(h[:,0]<5,2,np.where(h[:,0]>=15,3,(h[:,1]>9).astype(int)))
    assert np.all(np.bincount(labels)>0)
    maps=[]
    for key in select:
        X,Y=matrix(h,z,key)
        X=Q.T@X
        G=X@X.T
        E=X@Y.T
        R=Y@Y.T
        # All response statistics use the same latent amplitude.
        H=np.linalg.inv(G+noise**2*np.eye(n-1))
        both=Q@H
        co=both@Q.T
        co=(co+co.T)*.5
        action=both@E
        var=R-E.T@H@E
        residual=np.trace(var)
        logdet=-np.linalg.slogdet(H)[1]
        # For correlated changes conditional variance in the proposed
        # direction matters more than average marginal amplitude.
        tmp=np.zeros((n,n))
        for j in range(4):
            index=np.flatnonzero(labels==j)
            part=co[:,index]
            tmp[:,index]=np.linalg.solve(co[np.ix_(index,index)],part.T).T
        maps.append((co,action,logdet,residual,np.trace(R),(var+var.T)*.5,tmp))
    return tuple(np.stack(q) for q in zip(*maps))


def bank(mode,device,noise=.017,select=None):
    keys=tuple(proposals()) if select is None else tuple(select)
    h,b,logdet,res,tot,var,diff=blocks(mode,noise,keys)
    def tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a),device=device,dtype=torch.double)
    def flat(x):
        return tensor(x.transpose(1,0,2).reshape(x.shape[1],-1))
    idx=np.array([int(k[0]=="wave")for k in keys])
    group=np.bincount(idx,minlength=2)
    prior=1./group[idx]
    prior=prior/prior.sum()
    return flat(h),flat(b),tensor(logdet),tensor(res),tensor(tot),tensor(var),flat(diff),tensor(np.log(prior)),tensor(idx)


def predict(x,lib,temp=.48):
    h,b,det,res,tot,var,diff,prior,wave=lib
    # Center first, in double precision, to avoid numerical cancellation.
    a=x.double()
    a=a-a.mean(1,keepdim=True)
    scale=a.square().mean(1,keepdim=True).sqrt().clamp_min(1.e-20)
    a=a/scale
    n=a.size(1)
    z=(a@h).reshape(len(a),-1,n)
    power=(z*a[:,None]).sum(2).clamp_min(1.e-16)/(n-1)
    logp=-.5*((n-1)*power.log()+det)
    post=(temp*logp+prior).softmax(1)
    u=(a@b).reshape(len(a),-1,16)
    mean=(post[:,None]@u).squeeze(1)
    # Integrate the unknown global amplitude analytically.
    s=power*((n-1.)/(n-3.))
    ans=mean*scale
    between=(u-mean[:,None]).square().sum(2)
    inside=(post*res*s).sum(1)
    spread=(post*between).sum(1)
    signal=mean.square().sum(1)
    out=signal/(signal+inside+spread).clamp_min(1.e-18)
    # Compare the predicted change to a zero increment along its own
    # direction. Cantelli gives a probability lower bound for the
    # specified conditional mixture only.
    delta=(mean[:,None]@u.transpose(1,2)).squeeze(1)-signal[:,None]
    row=(post*s)@var.flatten(1)
    along=((mean[:,None]@row.view(-1,16,16)).squeeze(1)*mean).sum(1)
    risk=along.clamp_min(0.)+(post*delta.square()).sum(1)
    lower=signal.square()/(signal.square()+4.*risk).clamp_min(1.e-25)
    # PRESS residual for each candidate. The marginal mixture weights
    # are computed on full observations, so this tests compatibility
    # after model choice and is not an unbiased external test.
    e=(a@diff).view(len(a),-1,n).square().mean(2)
    residual=(post*e).sum(1).clamp_min(0.).sqrt()
    raw=((post*tot*s).sum(1)).clamp_min(1.e-20)
    xtra=torch.stack([out,lower,residual,inside/raw,spread/raw,
                   (post*logp).sum(1)/(n-1),post@wave,post.square().sum(1),
                   signal.sqrt(),power.min(1).values],1)
    return torch.cat([ans,xtra],1)


def evaluate(x,lib,batch=96,temp=.48):
    return torch.cat([predict(z,lib,temp)for z in x.split(batch)])
