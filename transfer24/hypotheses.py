"""A budgeted set of possible interiors consistent with one exterior.

We start a fixed number of inverse solves regardless of the true physics.
Each produces independent diagnostics at the receiver. None takes a law,
grid clock, medium, speed, event index or adjacent sample as input.
"""
from pathlib import Path
import time
import numpy as np
from . import inverse as I, mixture as M, groups as G

B = G.B


def features(x):
    energy = B.rms(x)
    sigma = x.std(axis=1)
    speed = B.rms(x[:,:8]-x[:,8:16])
    return np.stack([energy,sigma,speed],1)


def prior(x,bank,eps=.03):
    """Profile location, scale and motion against the simulated ensembles."""
    ans = []
    a = np.asarray(x,dtype="f8")
    e = features(a)
    d = a-a.mean(axis=1,keepdims=True)
    w = d/e[:,1:2].clip(1.e-8)
    for key in bank:
        z = np.asarray(bank[key][:,:75],dtype="f8")
        v = features(z)
        z = (z-z.mean(axis=1,keepdims=True))/v[:,1:2].clip(1.e-8)
        cov = z.T@z/len(z)
        p = np.linalg.cholesky(cov+eps*np.eye(len(cov)))
        scale = (np.linalg.solve(p,w.T)**2).mean(axis=0).clip(1.e-10)
        rate = np.log((v[:,2]+1.e-7)/(v[:,1]+1.e-7))
        speed = np.log((e[:,2]+1.e-7)/(e[:,1]+1.e-7))
        t1 = (speed-rate.mean())/rate.std().clip(.2)
        t2 = (np.log(e[:,1]+1.e-7)-np.log(v[:,1]+1.e-7).mean())/np.log(v[:,1]+1.e-7).std().clip(.55)
        ans.append(-np.log(np.diag(p)).sum()-37.*np.log(scale)-.5*t1*t1-.5*t2*t2)
    return np.stack(ans,1)


def candidates(x,mode,pr,steps=46,budget=6,eps=.12,n=40,reg=.0015,moving=True,keep_paths=False):
    if x.shape!=(len(x),75) or pr.shape!=(len(x),2):
        raise ValueError("masked observations")
    first = mode=="Twelve"
    data = []
    for layer in (True,False):
        q,s,v = I.packet(mode,layer)
        p,sp,cost,ll = I.proposals(x,mode,layer,eps=eps)
        estimate,risk,_ = I.order(x,mode,layer,r=2.4,eps=.2 if first else .07)
        count = (cost[:,:,1:]+.05*np.arange(4)).argmin(2)+2
        data.append((s,p,ll,count,estimate,risk))
    ll = np.stack([z[2] for z in data],1)
    # Both priors receive identical treatment. Normalize within family
    # before using the simulated data evidence to allocate effort.
    score = (ll-ll.max(2,keepdims=True))/3.5
    score += np.log(M.responsibility(pr/2.5).clip(.02))[:,:,None]
    flat = score.reshape(len(x),-1)
    order = np.argsort(-flat,axis=1)[:,:budget]
    latent = []
    picks = []
    for a,row in enumerate(order):
        answers = []
        ans = []
        for idx in row:
            label,j = divmod(int(idx),ll.shape[-1])
            s,p,_,k,_,_ = data[label]
            start = p[a,j,:k[a,j]]
            v,e,c,t,nf = I.tune(x[a],start,s[j],label==0,mode,n=n,steps=steps,
                                 moving=moving,strength=reg)
            if keep_paths:
                answers.append(t)
            ans.append(np.r_[label,j,s[j],e,c,nf,k[a,j],flat[a,idx],v[75:]])
        picks.append(np.stack(ans))
        latent.append(answers)
    extra = {"latent":latent} if keep_paths else {}
    return dict(**extra,fit=np.stack(picks),prior=pr,likelihood=ll,order=order,
                linear=np.stack([d[4]for d in data],1),trust=np.stack([d[5]for d in data],1))


def retrieve(record,tau=.04,prior_scale=.15,mix=.5,cap=None):
    g = record["fit"][:,:cap]
    evidence = -(g[:,:,3]+.0015*g[:,:,4])/tau+prior_scale*g[:,:,7]
    w = M.responsibility(evidence)
    a = M.responsibility(record["prior"]/2.5)
    z = (a[:,:,None]*record["linear"]).sum(1)
    f = (w[:,:,None]*g[:,:,8:]).sum(1)
    variance = (w[:,:,None]*(g[:,:,8:]-f[:,None])**2).sum((1,2))
    y = z+mix*(f-z)
    power = (y*y).sum(1)
    score = power/(power+variance).clip(1.e-12)
    return y,score,f,z
