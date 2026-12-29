"""Sparse sums of common-clock waves fit from exterior measurements only.

A fixed-width search uses the residual to propose the next spatial wave.
Repeated local refinements jointly vary *all* wave vectors. A shared
clock alone never suffices to replace the reference.
"""
import numpy as np
import torch
from reach53.aperture import CORE
from .subspace63 import norm,center

GRID=96
BEAM=5
STEPS=4


class Bundle:
    def __init__(self,xy,device):
        tt=lambda z:torch.as_tensor(z,device=device,dtype=torch.double)
        self.xy=tt(xy)
        self.target=tt(np.asarray(CORE)+.5)
        # Expand over a uniform torus, then refine off grid.
        axis=np.arange(GRID)*(2.*np.pi/GRID)-np.pi
        self.grid=tt(np.stack(np.meshgrid(axis,axis),-1).reshape(-1,2))
        z=torch.exp(1j*(self.grid@self.xy.T))
        z=center(z)
        self.dict=(z/torch.linalg.vector_norm(z,dim=1,keepdim=True).clamp_min(1.e-9)).conj().T.contiguous()
        self.eye={k:torch.eye(k,dtype=torch.double,device=device) for k in range(1,9)}

    def refine(self,z,k,iters=5):
        """Damped variable projection on the centered complex responses."""
        n,b,m,_=k.shape
        eye=self.eye[m]
        for i in range(iters+1):
            phase=torch.exp(1j*(k@self.xy.T))
            phi=center(phase)
            cov=phi.conj()@phi.transpose(-1,-2)
            ridge=eye*(self.xy.size(0)*1.e-7)
            rhs=(phi.conj()*z[:,None,None]).sum(-1)
            amp=torch.linalg.solve(cov+ridge,rhs.unsqueeze(-1)).squeeze(-1)
            left=z[:,None]-(amp[:,:,:,None]*phi).sum(2)
            if i==iters:break
            partial=center(1j*phase[:,:,:,None]*self.xy.T*amp[:,:,:,None,None]).flatten(2,3)
            # Remove all components that can be produced by re-fitting amplitudes.
            alpha=torch.linalg.solve(cov+ridge,phi.conj()@partial.transpose(-1,-2))
            deriv=partial-alpha.transpose(-1,-2)@phi
            coef=(deriv.conj()@deriv.transpose(-1,-2)).real
            offset=(deriv.conj()*left[:,:,None]).sum(-1).real
            scale=coef.diagonal(dim1=-2,dim2=-1).mean(-1)
            h=coef+self.eye[2*m]*(scale[:,:,None,None]*.0005+1.e-18)
            delta=torch.linalg.solve(h,offset.unsqueeze(-1)).reshape(n,b,m,2)
            k=k+delta.clamp(-.055,.055)
        return k,amp,left

    def decompose(self,z,c,sin):
        # z is centered and normalized to unit complex RMS.
        k=None
        n=len(z)
        r=z[:,None]
        labels=[]
        ii=torch.arange(n,device=z.device)[:,None]
        for m in range(1,STEPS+1):
            b=r.size(1)
            score=(r.reshape(n*b,-1)@self.dict).abs().reshape(n,b,GRID,GRID)
            peak=(score>=score.roll(1,-1))&(score>score.roll(-1,-1))
            peak&=(score>=score.roll(1,-2))&(score>score.roll(-1,-2))
            take=BEAM if m==1 else 2
            choice=score.masked_fill(~peak,-torch.inf).flatten(2).topk(take,2).indices
            new=self.grid[choice].reshape(n,b*take,1,2)
            if m>1:new=torch.cat((k.repeat_interleave(take,1),new),2)
            k,a,r=self.refine(z,new)
            residual=norm(r.abs())
            order=residual.argsort(1)[:,:BEAM]
            k,a,r=k[ii,order],a[ii,order],r[ii,order]
            error=residual[ii,order]
            wave=a[:,:,:,None]*torch.exp(1j*(k@self.target.T))
            delta=center((wave.sum(2)*torch.complex(c-1.,-sin)[:,None,None]).real)
            labels.append((error,delta,a.abs().sum(2)))
        err,change,amount=(torch.cat(q,1)for q in zip(*labels))
        size=torch.arange(1,STEPS+1,device=z.device).repeat_interleave(BEAM)
        # Account for complexity, unstable amplitude cancellation and target ambiguity.
        stat=err.square()+(.004**2)*size[None]+.001*(amount-5.).relu().square()
        mix=(-stat/.00008).softmax(1)
        out=(change*mix[:,:,None]).sum(1)
        uncertainty=((mix*norm(change-out[:,None]).square()).sum(1)).sqrt()
        fit=(stat*mix).sum(1).sqrt()
        center_size=norm(out)
        agreement=(1.-uncertainty/(.2*center_size).clamp_min(1.e-15)).clamp(0.,1.)
        agree=(center_size/(1.-c).clamp_min(1.e-9).sqrt()<2.3).double()
        power=((.055-fit)/.044).clamp(0.,1.)*agree*agreement
        return out,power,fit,uncertainty,mix@size.double()

    def transfer(self,previous,now,params,single):
        c,harmonic,_=params
        u,v=center(previous.double()),center(now.double())
        sin=(1.-c.square()).clamp_min(1.e-12).sqrt()
        w=torch.complex(u,(v-c[:,None]*u)/sin[:,None])
        mag=norm(w.abs())
        out=torch.zeros(len(u),20,dtype=u.dtype,device=u.device)
        ids=torch.where((mag>1.e-28)&(harmonic>.2)&(single<.995))[0]
        if len(ids):
            x,power,err,scatter,size=self.decompose(w[ids]/mag[ids,None],c[ids],sin[ids])
            out[ids,:16]=x*mag[ids,None]
            out[ids,16:]=torch.stack((power*harmonic[ids],err,scatter,size),1)
        return out[:,:16],out[:,16:]
