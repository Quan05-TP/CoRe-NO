"""Common 4,060 + 75 input contract for full-history neural competitors.

Sensor differences are formed in double precision. Retain the lagged
level of every sensor, not just two-point differences. No normalization
using a target field or another held-out trajectory.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import layout74 as l,cov79 as cv,shell75 as s

ARMS=("Deep80","GRU80","Fourier80","Attention80","Ridge80")
EPS=1.e-30
HD=208
QD=80
D=128
FEATURES=HD*20+QD


@lru_cache(None)
def keys(g,device):
    cells,_,hi,lo=cv.offsets(g)
    xy=l.past(g)[0]
    assert (cells[:33]==s.sensor(g,0)[0]).all()
    assert (xy[hi]-xy[lo]==[0,0,1]).all()
    early=l.past(g)[1][:,0,:9]
    assert (xy[lo[:,:9]]-xy[early]==[0,0,1]).all()
    assert np.array_equal(np.sort(np.hstack((lo,hi,early)).ravel()),np.arange(4060))
    a,b=s.sensor(g,0)[1:]
    assert np.array_equal(np.sort(np.r_[a,b,:9]),np.arange(75))
    return [torch.as_tensor(x,device=device)for x in (lo,hi,early,b,a)]


def ctr(x):
    return x-x.mean(-1,True)


def rms(x):
    return x.square().mean(-1,True).clamp_min(EPS*EPS).sqrt()


def signed(x):
    return x.asinh()


def prepare(h,q,g):
    assert h.ndim==q.ndim==2 and h.shape[1]==4060 and q.shape==(len(h),75)
    lo,hi,early,b,a=keys(g,h.device)
    h,q=h.double(),q.double()
    num=len(h)
    x=q[:,b]
    inc=q[:,a]-x
    lag=x[:,:9]-q[:,:9]
    raw=inc.mean(-1,True)
    # History and packet have separate RMS. The two scale ratios, relative
    # means and absolute signed offsets (in packet units) remain observable.
    X=h[:,lo]
    d=h[:,hi]-X
    dlag=X[:,:,:9]-h[:,early]
    du=rms(ctr(d))
    d0=rms(ctr(inc))
    u=(d0+.08*rms(ctr(lag))+.025*du.mean(1)+.01*rms(inc)).clamp_min(EPS)
    z=rms(ctr(x))+.05*rms(ctr(X)).mean(1)+u
    v=rms(ctr(X))+.05*z[:,None]
    w=du+.08*rms(ctr(dlag))+.025*u[:,None]+.01*rms(d)
    history=torch.cat((ctr(X)/v,ctr(d)/w,signed(dlag/w),
                  signed((X.mean(-1,True)-x.mean(-1,True)[:,None])/z[:,None]),
                  signed(d.mean(-1,True)/w),(v/z[:,None]).log(),(w/u[:,None]).log(),
                  signed(dlag.mean(-1,True)/w)),-1)
    current=torch.cat((ctr(x)/z,ctr(inc)/u,signed(lag/u),
                       signed(raw/u),(z/u).log(),signed(x.mean(-1,True)/z),
                       signed(lag.mean(-1,True)/u),torch.full_like(u,(g-9.)/5.)),-1)
    features=torch.cat((history.reshape(num,-1),current),1).float()
    assert features.shape==(num,FEATURES)
    return features,raw,u


def unpack(t):
    return t[:,:-QD].reshape(-1,4,5,HD),t[:,-QD:]


def mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.GELU(),nn.Linear(b,c))


def decoder(n):
    return nn.Sequential(nn.LayerNorm(n),mlp(n,256,17))


def output(o):
    return ctr(o[...,:16])+.25*o[...,16:]


class Deep(nn.Module):
    """Separable branch and coordinate trunk on a fixed query lattice."""
    def __init__(self):
        super().__init__()
        self.branch=nn.Sequential(nn.Linear(FEATURES,320),nn.GELU(),nn.Linear(320,192))
        self.short=nn.Linear(QD,192)
        self.encode=nn.Sequential(nn.LayerNorm(192),mlp(192,256,D+1))
        self.register_buffer("pts",torch.tensor(np.array(l.CORE)+.5,dtype=torch.float32))
        self.trunk=mlp(2,128,D)

    def forward(self,t):
        b=self.encode(self.branch(t)+self.short(t[:,-QD:]))
        return ctr(b[:,:D]@self.trunk(self.pts).T/D**.5)+.25*b[:,D:]


class Recurrent(nn.Module):
    """SHRED-style sequence decoder. Use an explicit GRU for graph capture."""
    def __init__(self):
        super().__init__()
        self.cond=nn.Linear(QD,D)
        self.embed=nn.Linear(HD*4,3*D)
        self.gate=nn.Linear(D,3*D)
        self.decode=decoder(2*D)

    def forward(self,t):
        h,q=unpack(t)
        h=self.embed(h.transpose(1,2).flatten(2))
        x=self.cond(q)
        state=x.tanh()
        for a in h.unbind(1):
            r,z,y=a.chunk(3,-1)
            rr,zz,yy=self.gate(state).chunk(3,-1)
            z=(z+zz).sigmoid()
            state=state*z+(1.-z)*(y+(rr+r).sigmoid()*yy).tanh()
        return output(self.decode(torch.cat((state,x),1)))


class Layer(nn.Module):
    """Full-band complex Fourier convolution over the five-window time axis."""
    def __init__(self,n):
        super().__init__()
        self.n=n
        self.point=nn.Linear(n,n)
        self.norm=nn.LayerNorm(n)
        self.mix=nn.Parameter(torch.randn(3,n,n,2)/n**.5)
        w=2*np.pi*np.arange(3)[:,None]*np.arange(5)/5
        self.register_buffer("c",torch.tensor(np.cos(w),dtype=torch.float32))
        self.register_buffer("s",torch.tensor(np.sin(w),dtype=torch.float32))
        self.register_buffer("weight",torch.tensor([[1.],[2.],[2.]])/5)

    def forward(self,z):
        x=self.norm(z)
        a=(self.c@x).transpose(0,1)
        b=(-self.s@x).transpose(0,1)
        r,i=self.mix.unbind(-1)
        u=(a@r-b@i).transpose(0,1)
        v=(a@i+b@r).transpose(0,1)
        out=(self.c*self.weight).T@u-(self.s*self.weight).T@v
        return z+F.gelu(out+self.point(x))


class Fourier(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift=nn.Linear(HD*4,D)
        self.q=nn.Linear(QD,D)
        self.conv=nn.Sequential(*(Layer(D)for _ in range(4)))
        self.decode=decoder(3*D)

    def forward(self,t):
        h,q=unpack(t)
        x=self.q(q)
        z=self.conv(self.lift(h.transpose(1,2).flatten(2))+x[:,None])
        return output(self.decode(torch.cat((x,z[:,-1],z.mean(1)),1)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(D)
        self.qkv=nn.Linear(D,D*3)
        self.out=nn.Linear(D,D)
        self.ff=nn.Sequential(nn.LayerNorm(D),mlp(D,2*D,D))

    def forward(self,x):
        q,k,v=self.qkv(self.norm(x)).unflatten(-1,(3,4,D//4)).transpose(1,3).unbind(2)
        z=((q@k.transpose(-1,-2))*(D//4)**-.5).softmax(-1)@v
        y=x+self.out(z.transpose(1,2).flatten(2))
        return y+self.ff(y)


class Attention(nn.Module):
    """Full token interaction before reading out the query token."""
    def __init__(self):
        super().__init__()
        self.lift=nn.Linear(HD,D)
        self.q=nn.Linear(QD,D)
        self.pos=nn.Parameter(torch.randn(21,D)*.08)
        self.mixer=nn.Sequential(*(Block()for _ in range(4)))
        self.decode=decoder(2*D)

    def forward(self,t):
        h,q=unpack(t)
        x=self.q(q)
        z=torch.cat((x[:,None],self.lift(h.flatten(1,2))),1)+self.pos
        return output(self.decode(torch.cat((x,self.mixer(z)[:,0]),1)))


class Ridge(nn.Module):
    """Learn a bilinear in-context map plus a direct decoder.

    Iterative linear regression with a fixed number of regularized
    Landweber steps has a differentiable, CUDA-graph safe implementation.
    """
    def __init__(self):
        super().__init__()
        self.h=mlp(HD,192,D)
        self.q=mlp(QD,192,D)
        self.main=decoder(2*D)
        self.gate=mlp(2*D,128,16)
        self.alpha=nn.Parameter(torch.tensor(-2.))
        self.bias=nn.Linear(D,16)

    def forward(self,t):
        history,q=unpack(t)
        history=history.flatten(1,2)
        h=self.h(history)
        u=self.q(q)
        k=F.normalize(h,dim=-1)
        x=F.normalize(u,dim=-1)
        gram=k@k.transpose(-1,-2)
        rhs=k@x[:,:,None]
        coef=rhs*.1
        for _ in range(7):
            coef=coef+.087*(rhs-gram@coef-self.alpha.exp()*coef)
        y=ctr(history[:,:,178:194])
        pred=(coef.transpose(1,2)@(y-self.bias(h))).squeeze(1)
        cat=torch.cat((u,h.mean(1)),1)
        return output(self.main(cat))+ctr(pred*self.gate(cat).tanh())


NETWORK=dict(zip(ARMS,(Deep,Recurrent,Fourier,Attention,Ridge)))


def make(kind):
    return NETWORK[kind]()


def objective(p,y):
    err=p-y
    e=ctr(err)
    spatial=(e.square().mean(1)+.00004).sqrt()
    dc=(err.mean(1).square()+.00004).sqrt()
    return (spatial+.18*dc).mean()


def loss(model,rows,unused):
    return objective(model(rows[:,:FEATURES]),rows[:,FEATURES:])


def normalized(h,q,g,y):
    z,offset,u=prepare(h,q,g)
    target=((y.double()-offset)/u).clamp(-25.,25.).float()
    return torch.cat((z,target),1)


def estimate(model,h,q,g):
    z,offset,u=prepare(h,q,g)
    return model(z).double()*u+offset
