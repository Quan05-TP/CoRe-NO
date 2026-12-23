"""Measure how much uncertainty can be removed within repeated initial states.

Two disjoint tasks: contrasts between independent realizations (centers
cancel) and single-realization forecasting (a center model is required).
No dispersion, group averages, or proxy velocities from the test groups
are visible to any reader. Geometry is the 196 archived real coefficients.
"""
from pathlib import Path
import json
import numpy as np
from . import budget as b,grouped as g
from ..h15.ranges import sha

PIN="199ba1541906c55b9067abcd99804aa628d38f930679732422a022b5f3a9b509"
K=g.SAMPLES
N=g.N
STEPS=len(g.MEASURE)
LEADS=len(g.FUTURE)
WINDOWS=(0,16,40,75)
SPLIT=60

def register(root):
    raw=(root/"manifest.json").read_bytes()
    if sha(raw)!=PIN:raise ValueError("repeated condition split")
    return json.loads(raw)

def drift(s,u):
    # Linear predictor of each scalar coordinate from the initial
    # coefficient. No velocity. Never use a held coordinate to estimate
    # the displacement of any other realization.
    x=u.reshape(len(s),u.shape[1],-1,N).mean(1)
    y=s[:,None,:]
    g=(s*s).sum(0)
    prior=(y*x).sum(0).sum(1,keepdims=True)/g.sum()
    return ((y*x).sum(0)+.02*g.mean()*prior)/(g+.02*g.mean())

def cross(s,u):
    y=u.mean(1)
    G=s.T@s
    return np.linalg.solve(G+np.eye(len(G))*(.13*np.trace(G)/len(G)),s.T@y)

def center(s,fit,kind):
    if kind=="Direct":return (s@fit)[:,None]
    if kind=="Diagonal":return (s[:,None]*fit).reshape(len(s),1,-1)
    if kind=="Zero":return np.zeros((len(s),1,fit.shape[-1]))
    raise ValueError(kind)

def moments(s,x,y,kind):
    # All covariances are estimated on the training split. Contrast
    # removes the entire effect of the observed initial condition.
    if kind=="Conditional":
        return x-x.mean(1,keepdims=True),y-y.mean(1,keepdims=True)
    if kind=="Diagonal":
        return x-center(s,drift(s,x),kind),y-center(s,drift(s,y),kind)
    if kind=="Naive":return x,y
    if kind=="Persistence":return b.residuals(s,x,y)
    raise ValueError(kind)


def shrinkage(x,y):
    """Train-replicate estimate of the stable *off-diagonal* fraction.

    The two empirical moments share a population parameter under iid
    sampling of groups. A train-only plug-in coefficient approximates
    the best population shrinkage of the averaged estimate. Splitting
    by initial condition also prices group-to-group variation.
    """
    split=[np.arange(i,len(x),2)for i in range(2)]
    a,c=[b.gram(x[i],y[i])for i in split]
    diag=(np.arange(a.shape[0])[:,None]%N==np.arange(a.shape[1])%N)
    a[diag],c[diag]=0.,0.
    signal=(a*c).sum()
    total=((a+c)**2).sum()*.25
    return float(np.clip(signal/max(total,1.e-25),0.,1.))

def adjust(mat,alpha):
    idx=np.arange(mat.shape[0])[:,None]%N==np.arange(mat.shape[1])%N
    return np.where(idx,mat,mat*alpha)

def estimate(x,y,rho="Auto",ridge=.015):
    a=b.gram(x,x)
    c=b.gram(x,y)
    v=(y*y).mean((0,1))
    if rho=="Auto":
        u=shrinkage(x,x)
        w=shrinkage(x,y)
        # A joint covariance blend preserves positive semidefiniteness.
        rho=.5*(u+w)
    if not (0.<=rho<=1.):raise ValueError("covariance shrinkage")
    d=adjust(a,rho)
    d.flat[::len(d)+1]+=max(np.trace(a)*ridge/len(d),1.e-20)
    e=adjust(c,rho)
    return d,e,v,float(rho)


def rule(cov,policy="Trace",k=K,seed=1951):
    A,B,V,_=cov
    if policy=="Last":
        return b.path(A,B,k,"Trace",np.arange(len(A)-N,len(A)))[0]
    if policy=="Random":
        return np.random.default_rng(seed).permutation(len(A))[:k]
    if policy=="Uniform":
        j=np.arange(k)
        return ((j%STEPS)*N+(j*73+11)%N).astype(int)
    if policy=="Standard":
        return b.path(A,B/(V+V.mean()*.05)**.5,k)[0]
    return b.path(A,B,k,policy)[0]


def regression(cov,ids):
    a,c,v,_=cov
    G=a[np.ix_(ids,ids)]
    m=np.linalg.solve(G,c[ids])
    # Expected squared uncertainty reduction for each target component
    # under the fitted linear-Gaussian working law.
    d=(c[ids]*m).sum(0)
    return m,d/v.clip(min=1.e-20)


def captured(p,y):
    # Source validation or final post-seal scoring only.
    return 1.-((y-p)**2).sum((-1,-2))/(y**2).sum((-1,-2)).clip(min=1.e-22)


def greedy(cov,k=K,policy="Trace",restricted=None):
    """Batched Cholesky residual design without constructing k dense Schur complements."""
    A,B,V,_=cov
    n=len(A)
    mask=np.ones(n,bool)
    if restricted is not None:
        mask[:]=False
        mask[restricted]=True
    if policy=="Last":
        mask[:n-N]=False
        policy="Trace"
    if policy=="Uniform" or policy=="Random":return rule(cov,policy,k)
    if policy=="Standard":
        B=B/(V+.05*V.mean())**.5
        policy="Trace"
    if mask.sum()<k:raise ValueError("insufficient sensors")
    strength=np.einsum("ij,ij->i",B,B)
    variance=np.diag(A).copy()
    baseline=strength/variance.clip(min=1.e-22)
    directions=np.zeros((k,n))
    response=np.zeros((k,B.shape[1]))
    keep=[]
    for i in range(k):
        val=variance.clip(min=1.e-22)
        if policy=="Trace":score=strength/val
        elif policy=="Magnitude":score=val
        elif policy=="Joint":score=strength
        elif policy=="Static":score=baseline
        else:raise ValueError(policy)
        j=int(np.argmax(np.where(mask,score,-np.inf)))
        norm=np.sqrt(val[j])
        d=directions[:i,j]
        u=(A[:,j]-d@directions[:i])/norm
        w=(B[j]-d@response[:i])/norm
        cross=B@w-directions[:i].T@(response[:i]@w)
        strength+=np.dot(w,w)*u**2-2*u*cross
        variance-=u*u
        directions[i]=u
        response[i]=w
        keep.append(j)
        mask[j]=False
    return np.array(keep)
