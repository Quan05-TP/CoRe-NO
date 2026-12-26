"""Conditional innovations from a bank of unlabelled response laws."""
from dataclasses import dataclass
import numpy as np
import torch
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    class threadpool_limits:
        @classmethod
        def wrap(cls,limits):
            # Runtime worker environment forces single-threaded BLAS.
            return lambda fn:fn
from . import laboratory as L


def center(x):
    mu=x.mean(1,keepdims=True)
    return mu,x.std(1,keepdims=True).clip(1e-10)


def features(x,inst):
    # Descriptors depend on relative phase, not the level or scale.
    assert x.shape[1]==67
    mu,s=center(x)
    q=(x-mu)/s
    stats=inst.features(q)
    a=[]
    p=inst.prefix
    for t in [0,-1,-2,-3]:
        v=q[:,p[:,2]==t]
        a.extend((np.log(.015+np.std(v,1)),np.abs(v.mean(1))))
    for i,j in inst.pairs:
        f,g=q[:,i],q[:,j]
        a.append((f*g).mean(1)/np.sqrt((f*f).mean(1)*(g*g).mean(1)+.005))
        a.append(np.log(.03+np.max(np.abs(f-g),1)))
    return np.column_stack([stats[:,:6].clip(-6.,3.),stats[:,7],*a])


def soft(a):
    b=np.exp(a-a.max(axis=1,keepdims=True))
    return b/b.sum(axis=1,keepdims=True)


def groups(f,n):
    rng=np.random.default_rng(43619)
    centers=f[rng.choice(len(f),size=n,replace=False)]
    sq=(f*f).sum(1,keepdims=True)
    for _ in range(25):
        d=sq+(centers**2).sum(1)-2.*f@centers.T
        idx=np.argmin(d,1)
        size=np.bincount(idx,minlength=n)
        centers=np.stack([f[idx==j].mean(0) if size[j] else centers[j] for j in range(n)])
    return centers


def fit(block,weights,shrink):
    # Odd symmetry is enforced by including the negative of every example.
    a=block.T@(block*(weights/weights.sum())[:,None])
    diag=a.diagonal()
    a.flat[::len(a)+1]+=shrink*(.85*diag+.15*np.mean(diag[:67]))
    h=a[67:,:67]@np.linalg.inv(a[:67,:67])
    r=a[67:,67:]-h@a[:67,67:]
    return h,(r+r.T)*.5


@dataclass
class Bank:
    inst:object
    stats:tuple
    centers:np.ndarray
    transfer:np.ndarray
    residual:np.ndarray
    logprior:np.ndarray

    def posterior(self,x,temperature):
        mean,sd=self.stats
        f=((features(x,self.inst)-mean)/sd).clip(-4,4)
        d=np.sum((f[:,None]-self.centers)**2,2)
        return self.logprior-d/temperature

    def export(self,path):
        np.savez(path,mean=self.stats[0],sd=self.stats[1],centers=self.centers,
                 transfer=self.transfer,residual=self.residual,logprior=self.logprior)


def restore(path):
    with np.load(path,allow_pickle=False)as z:
        return Bank(L.instrument(),(z['mean'],z['sd']),z['centers'],z['transfer'],
                    z['residual'],z['logprior'])


@threadpool_limits.wrap(limits=2)
def train(data,clusters=32,shrink=.001,temperature=4.):
    assert data.shape[1]==371 and data.dtype==np.float32
    inst=L.instrument()
    x=data[:,:67].astype(float)
    mean,scale=center(x)
    a=data.astype(float)
    a[:,:355]-=mean
    # Robust weights temper high-amplitude transients on the training fold.
    a/=np.maximum(scale,np.sqrt((a*a).mean(1,keepdims=True))/3.)
    f=features(x,inst)
    m=f.mean(0)
    s=f.std(0).clip(.25)
    f=((f-m)/s).clip(-4,4)
    centers=groups(f,clusters)
    distance=(f*f).sum(1,keepdims=True)+(centers**2).sum(1)-2.*f@centers.T
    w=soft(-distance/temperature)
    laws=[]
    for weights in w.T:
        ix=weights>weights.max()*1.e-4
        laws.append(fit(a[ix],weights[ix],shrink))
    h,r=map(np.stack,zip(*laws))
    assert np.linalg.eigvalsh(r).min()>0
    return Bank(inst,(m,s),centers,h,r,np.log(w.mean(0)))


class Queries:
    """The evaluator's access counter. Policies get only ask(), and the prefix."""
    def __init__(self,a):
        self.m=a
        self.used=[]

    def ask(self,idx):
        assert idx.dtype==torch.int64 and idx.shape==(len(self.m),)
        assert len(self.used)<8
        self.used.append(idx.detach().clone())
        return self.m.gather(1,idx[:,None])

    def design(self):
        p=torch.stack(self.used,-1)
        assert p.shape==(len(self.m),8)
        assert (torch.diff(p.sort(1).values,dim=1)>0).all()
        return p
