"""Infer a continuous spatial carrier from real measurements at three pilot ticks.

No frequency or number of hidden sources is supplied. The single-carrier
extension is a proposal. A poor fit disables it on a mixed response.
"""
import numpy as np
import torch
from reach53.aperture import CORE
from .subspace63 import norm,center

GRID=256
TOP=4


class Carrier:
    def __init__(self,xy,device):
        self.device=device
        tt=lambda q:torch.as_tensor(q,dtype=torch.double,device=device)
        self.xy=tt(xy)
        self.target=tt(np.asarray(CORE)+.5)
        self.grid=tt(np.arange(GRID)*(2*np.pi/GRID)-np.pi)
        pairs=[]
        for i in (0,1):
            j=1-i
            a,b=np.where((xy[:,None,j]==xy[None,:,j])&(xy[:,None,i]>xy[None,:,i]))
            d=(xy[a,i]-xy[b,i]).astype(int)
            diff,index=np.unique(d,return_inverse=True)
            incidence=np.eye(len(diff))[index]
            probe=np.exp(-1j*np.outer(diff,np.arange(GRID)*2*np.pi/GRID-np.pi))
            pairs.append((torch.tensor(a,device=device),torch.tensor(b,device=device),tt(incidence),
                          tt(diff),torch.as_tensor(probe,device=device)))
        self.pairs=pairs

    def roots(self,z,j):
        a,b,m,d,s=self.pairs[j]
        w=z[:,a]*z[:,b].conj()
        r=torch.complex(w.real@m,w.imag@m)
        val=(r@s).real
        good=(val>=val.roll(1,1))&(val>val.roll(-1,1))
        ind=val.masked_fill(~good,-torch.inf).topk(TOP,dim=1).indices
        k=self.grid[ind]
        for _ in range(5):
            ell=r[:,None]*torch.exp(-1j*k[:,:,None]*d)
            shift=(d*ell.imag).sum(2)
            slope=(d.square()*ell.real).sum(2)
            update=(shift/slope.clamp_min(1.e-42)).clamp(-.025,.025)
            k=k+update
        return k

    def transfer(self,previous,now,params):
        c,harmonic,_=params
        sin=(1.-c.square()).clamp_min(1.e-12).sqrt()
        u=center(previous.double())
        v=center(now.double())
        size=norm(u).clamp_min(1.e-36)
        w=torch.complex(u,(v-c[:,None]*u)/sin[:,None])/size[:,None]
        # A constant offset translates the phasors. Linear least squares
        # locates their common center from squared distances to the origin.
        x=torch.stack((w.real,w.imag),2)
        mat=x.transpose(1,2)@x
        b=x.transpose(1,2)@w.abs().square()[:,:,None]*.5
        eye=torch.eye(2,device=w.device,dtype=torch.double)
        trace=mat.diagonal(dim1=1,dim2=2).sum(1)[:,None,None]
        loc=torch.linalg.solve(mat+eye*(trace*1.e-10+1.e-25),b)[:,:,0]
        z=w-torch.complex(loc[:,0],loc[:,1])[:,None]
        k,h=[self.roots(z,j)for j in range(2)]
        p=torch.stack(torch.broadcast_tensors(k[:,:,None],h[:,None]),-1).reshape(len(z),-1,2)
        design=torch.exp(1j*(p@self.xy.T))
        phi=design-design.mean(2,True)
        gain=(phi.conj()*w[:,None]).mean(2)/phi.abs().square().mean(2).clamp_min(1.e-12)
        estimate=gain[:,:,None]*phi
        delta=(w[:,None]-estimate).abs()
        fit=norm(delta)/norm(w.abs()).clamp_min(1.e-20)[:,None]
        rephase=torch.complex(c-1.,-sin)
        target=gain[:,:,None]*torch.exp(1j*(p@self.target.T))
        update=(target*rephase[:,None,None]).real*size[:,None,None]
        trial=center(update)
        weights=(-fit.square()/.00015).softmax(1)
        f=(weights[:,:,None]*trial).sum(1)
        d=(weights*norm(trial-f[:,None]).square()).sum(1).sqrt()
        error=fit.amin(1)
        trust=harmonic*((.075-error)/.067).clamp(0.,1.)
        reliability=(1.-d/(.15*norm(f)).clamp_min(1.e-30)).clamp(0.,1.)
        return f,trust*reliability,error,d
