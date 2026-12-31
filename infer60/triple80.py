"""Joint inference of the midpoint, increment and acceleration spectrum.

The last channel exists on only nine stations. Never impute the other
acceleration sites or treat proxy responses as known on the target square.
The common kernel acts on history, the current request and unseen responses.
"""
import numpy as np
import torch
from functools import lru_cache
from . import flow80 as f,network80 as n,layout74 as l,sector80 as sec,adapt74 as base
from .passage import difference

D=torch.double
EPS=1.e-60
MODES=("Path","Even","Reverse","Pair","Separate")
R=3


def channel(h,g):
    lo,hi,el,_,_=n.keys(g,h.device)
    x=h[:,lo].double()
    y=h[:,hi].double()
    a=h[:,el].double()
    return tuple(f.contract(x)for x in ((x+y)*.5,y-x,y[...,:9]-2.*x[...,:9]+a))


def given(q,g):
    _,_,_,lo,hi=n.keys(g,q.device)
    x=q[...,lo].double()
    y=q[...,hi].double()
    return tuple(f.contract(x)for x in ((x+y)*.5,y-x,y[...,:9]-2.*x[...,:9]+q[...,:9].double()))


def matrix3(blocks):
    # The diagonal is real for a Hermitian spectral representation.
    return torch.cat([torch.cat([blocks[i,j]if i>=j else blocks[j,i].transpose(-1,-2)
                     for j in range(R)],-1)for i in range(R)],-2)


def inner(a):
    return a.transpose(-1,-2)@a/a.size(-2)


def conj(a):
    return a.transpose(-1,-2).conj()


def expand(y):
    return torch.stack([z for z in y],-1)


def power(x):
    return x.square().mean(-1,True).clamp_min(EPS).sqrt()


def blocks3(obs,use):
    return torch.cat([obs[...,i:j]for i,j in use],-1)


class Triple:
    def __init__(self,g,device):
        self.g=g
        self.device=device
        law=f.bank(g,device)
        self.law=law
        self.m=law.count
        self.sizes=[96,96,8]
        self.cuts=[0,96,192,200]
        self.slices=[slice(i,j)for i,j in zip(self.cuts,self.cuts[1:])]
        self.proj=[law.proj,law.proj,torch.tensor(difference(9).T,device=device,dtype=D)]
        self.chart=torch.block_diag(law.sub,law.sub,self.proj[-1])
        self.weight=law.mass
        self.B={}
        self.P={}
        for other in (0,2):
            for j in (0,2):
                k=min(other,j)
                npair=(other,j)
                prm=(self.proj[other],self.proj[j])
                grid=(prm[0].shape[0],prm[1].shape[0])
                pred=(49 if other==0 else 9,49 if j==0 else 9)
                old=law.atoms.unflatten(-1,(97,97))[...,:grid[0],:grid[1]]
                self.B[npair]=(prm[0].T@old@prm[1]).flatten(-2)
                self.P[npair]=torch.stack((law.re,law.im)).unflatten(
                    -1,(49,49))[...,:pred[0],:pred[1]].flatten(-2)
        self.eye=torch.eye(200,device=device,dtype=D)
        self.mask=torch.eye(R,device=device,dtype=D)
        self.idx=torch.cat([torch.arange(33,device=device),
                            49+torch.arange(33,device=device),
                            98+torch.arange(9,device=device)])
        self.dest=49+torch.arange(33,49,device=device)

    def key(self,i,j):
        return (2 if i==2 else 0,2 if j==2 else 0)

    def cov(self,p,fit=True):
        store=self.B if fit else self.P
        sizes=self.sizes if fit else (49,49,9)
        blocks={}
        for i in range(R):
            for j in range(i+1):
                a,b=store[self.key(i,j)]
                w=p[...,i,j]
                z=w.real@a
                if i!=j:z=z+w.imag@b
                blocks[i,j]=z.unflatten(-1,(sizes[i],sizes[j]))
        return matrix3(blocks)

    def adjoint(self,x):
        # For a block covariance map C = r cos - d sin, the imaginary
        # adjoint is the inner product with -sin. Conjugate the other side.
        z={}
        for i in range(R):
            for j in range(i+1):
                a,b=self.B[self.key(i,j)]
                y=x[...,self.slices[i],self.slices[j]].flatten(-2)
                re=y@a.T
                im=y@b.T if i!=j else re*0.
                z[i,j]=torch.complex(re,im)
                if i!=j:z[j,i]=z[i,j].conj()
        return torch.stack([torch.stack([z[i,j]for j in range(R)],-1)for i in range(R)],-2)

    def learn(self,values,it=24):
        y=[f.scatter(v@u)for v,u in zip(values,self.proj)]
        obs=torch.cat([a for a,b in y],-1)
        unit=tuple(b for a,b in y)
        p=(self.weight[:,None,None]*self.mask).expand(
            *obs.shape[:-2],self.m,3,3).to(torch.complex128)
        noise=obs.new_full((*obs.shape[:-2],3),.002)
        def traces(a):
            d=a.diagonal(dim1=-1,dim2=-2)
            return expand(t.sum(-1)for t in d.split(self.sizes,-1))
        def dot(A):
            return (A*p.conj()).real.sum((-1,-2))
        for k in range(it):
            nug=torch.cat([z[...,None].expand(*z.shape,m)for z,m in
                           zip(noise.unbind(-1),self.sizes)],-1)
            C=self.cov(p)+torch.diag_embed(nug)
            L,info=torch.linalg.cholesky_ex(f.plus(C))
            inv=torch.cholesky_solve(self.eye.expand_as(L),L)
            emp=inner(obs@inv)
            A,B=self.adjoint(inv),self.adjoint(emp)
            step=.95/(dot(A)+.08*dot(B)+.001)
            p=p+((p@(B-A))@p)*step[...,None,None]
            p=(p+conj(p))*.5
            noise=(noise*(traces(emp)/traces(inv).clamp_min(EPS)
                        ).clamp(.04,25.).sqrt()).clamp(1.e-8,.4)
        assert torch.isfinite(p).all()and torch.all(info==0)
        return p,noise,unit

    def predict(self,fit,q):
        p,noise,units=fit
        mask=self.mask
        pair=mask.new_tensor([[1,1,0],[1,1,0],[0,0,1]])
        # Orthogonal interventions on one common fitted program. The Pair
        # prediction masks the lag only at readout. The propagation estimate
        # itself still used all exterior timestamps.
        zero=torch.zeros_like(mask)
        real=torch.stack([mask*0.+1.]*3+[pair,mask])
        imag=torch.stack([mask*0.+1.,zero,mask*0.-1.,pair,zero])
        spec=torch.complex(p[...,None,:,:,:].real*real[:,None],
                           p[...,None,:,:,:].imag*imag[:,None])
        cov=self.cov(spec,False)
        obs=cov.index_select(-2,self.idx).index_select(-1,self.idx)
        dest=cov.index_select(-2,self.idx).index_select(-1,self.dest)@self.law.b
        tgt=cov.index_select(-2,self.dest).index_select(-1,self.dest)
        total=sec.ctr(tgt).diagonal(dim1=-1,dim2=-2).mean(-1)
        projected=self.chart.T@obs@self.chart
        K=self.chart.T@dest
        nug=torch.cat([z[...,None].expand(*z.shape,k)for z,k in
                       zip(noise.unbind(-1),(32,32,8))],-1)
        levels=q.new_tensor([0.,.002,.05],dtype=D)
        C=projected[...,None,:,:]+torch.diag_embed(nug[...,None,None,:]+levels[:,None])
        L,ok=torch.linalg.cholesky_ex(f.plus(C))
        U=K[...,None,:,:].expand(*L.shape[:-1],16)
        W=torch.cholesky_solve(U,L)
        var=total[...,None]-(W*U).sum((-1,-2))/16.
        assert torch.all(ok==0)and torch.isfinite(W).all()
        # Compare the history-inferred scale ratio, local scale ratios,
        # and an interpolated scale with bounded transfer of amplitude.
        z=given(q,self.g)
        cur=tuple(power(t)for t in z)
        joint=tuple((t/v).clamp(.33,3.)**.5*v for t,v in zip(cur,units))
        packets=[]
        for u in (units,cur,joint):
            vals=torch.cat([t/v for t,v in zip(z,u)],-1)
            packets.append((vals@self.chart)*u[1])
        y=torch.stack(packets,-2)
        out=torch.einsum("...qst,...mvtj->...qsmvj",y,W)
        return out,var,self.law.checks((
            torch.stack([p[...,0,0].real,p[...,1,1].real,
                         p[...,1,0].real,p[...,1,0].imag],-2),noise,*units[:2]))


@lru_cache(None)
def bank(g,device):return Triple(g,device)


def crossfit(h,q,g,it=24):
    law=bank(g,h.device)
    x,y=l.gather(h,g)
    h0=channel(h,g)
    train=law.learn([f.leave(a)for a in h0],it)
    historical=law.predict(train,x[:,:,0].unflatten(1,(4,5)))[0].flatten(1,2)
    field,var,meta=law.predict(law.learn(h0,it),q)
    return field,historical,var,meta
