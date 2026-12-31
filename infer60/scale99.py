"""Continuous inference of a shared spatial wavelength in a discrete propagator.

Parameterize temporal frequencies in units of the initial dictionary.
Dilation therefore acts on the observation map and the response map. A
change of apparent temporal speed can compensate that dilation, without
the physical speed or the simulation size being separately supplied.
"""
from functools import lru_cache
from pathlib import Path
import sys,time,torch,numpy as np
from . import double97 as a, movie94 as m, state94 as s, generator81 as gen
from .design80 import ctr,rms
from .registry import save,ar,table

ANCHORS=(141.,155.,171.,186.)
STEPS=8
ADJUST=6
FLOOR=1.e-6
D=torch.double


class Warp:
    fit_scale=True

    def spatial(self,j,rate,coords):
        k=self.k[j[:,None]]
        z=coords@k.transpose(-1,-2)
        return m.phase(z*rate[...,3,None,None])

    def design(self,item,theta,validation=True):
        if theta.size(-1)==3:return super().design(item,theta,validation)
        idx=(~self.hold if validation else torch.ones_like(self.hold))
        inc=self.profile(item,theta)
        wave=self.spatial(item["indices"],theta,self.uk)
        law=torch.exp(inc[...,None,:]*self.times[:,None])*item["scale"][:,None,None,:]
        return wave[:,:,self.mapping[idx]]*law[:,:,self.take[idx]],idx

    def step(self,item,theta,steps,validation=True):
        I=torch.eye(4,device=theta.device,dtype=D)
        lam=theta[...,0]*0.+FLOOR
        best=theta.clone()
        loss=torch.full_like(lam,torch.inf)
        coords=self.coords[~self.hold] if validation else self.coords
        mu=torch.full_like(lam,.014)
        for k in range(steps+1):
            b,L,solve,res,A,P=self.solve(item,theta,lam,validation)
            obj=res.square().sum(-1)+lam*b.square().sum(-1)
            good=obj<loss
            best=torch.where(good[...,None],theta,best)
            loss=torch.where(good,obj,loss)
            if k==steps:break
            u,v=b.chunk(2,-1)
            z=torch.complex(u,v)
            W=item["atom"]
            wave=self.k[item["indices"]][:,None]
            M=torch.cat((-1j*z[...,None]*W[...,:2],-z[...,None]*W[...,2:],
                         1j*z[...,None]*wave),-1)
            J=(A@M).real
            T=J[...,:3]*coords[:,2:3]
            R=(J[...,3:]*coords[:,:2]).sum(-1,True)
            J=torch.cat((T,R*float(self.fit_scale)),-1)
            J=J-J.mean(-2,True)
            U=J-P@solve(J)
            gram=m.transpose(U)@J
            step=m.transpose(J)@res[...,None]
            L0=m.cholesky(gram+I*(gram.diagonal(dim1=-1,dim2=-2).abs()*
                                  mu[...,None]+.0001)[...,None,:])
            d=torch.cholesky_solve(step,L0)[...,0]
            if k:d=torch.where(good[...,None],d,prior*.35)
            prior=d
            mu=torch.where(good,(mu*.5).clamp_min(.00003),(mu*3.).clamp_max(.3))
            trial=best+d
            theta=torch.cat((trial[...,:2].clamp(-22.,22.),trial[...,2:3].clamp(0.,.35),
                             trial[...,3:4].clamp(.82,1.18)),-1)
        return best

    def validation(self,item,theta):
        reg=theta[...,0]*0.+FLOOR
        b,L,solve,res,A,P=self.solve(item,theta,reg,True)
        yy=item["data"]
        val=self.hold
        inc=self.profile(item,theta)
        K=self.spatial(item["indices"],theta,self.uk)
        film=K[:,:,self.mapping[val]]*torch.exp(inc[...,None,:]*self.t[val,None])
        pred=m.project(b,m.xy(film*item["scale"][:,None,None,:])-m.xy(A).mean(-2,True))
        pred=pred+yy[:,None,~val].mean(-1,True)
        return rms(res),rms(pred-yy[:,None,val])/rms(yy[:,None,val])

    def track(self,item,theta):
        inc=self.profile(item,theta)[:,0]
        loc=torch.cat((self.query[:,:2],self.target[:,:2]),0)
        A=self.spatial(item['indices'],theta,loc)[:,0]
        B=A*torch.exp(inc[:,None,:]*self.age[:,None])*item["scale"][:,None]
        X,Y=B[:,:75],B[:,75:]
        Y=Y[:,16:]-Y[:,:16]
        return inc,X,Y-Y.mean(1,True)

    def adapt(self,h,q,modes,choices,length):
        item=self.initial(h,modes,choices)
        # First fit in fixed coordinates. Take the two most promising
        # fits before paying to vary the spatial scale.
        w=self.refine(item,item["theta"],4,FLOOR)
        reg=w[...,0]*0.+FLOOR
        e,v=self.replay(item,w,reg)
        idx=(v.log()+.3*e.log()).topk(2,largest=False).indices
        u=torch.arange(len(h),device=h.device)[:,None]
        init=w[u,idx]
        theta=torch.cat((init,torch.ones_like(init[...,:1])),-1)
        item.update(atom=item["atom"][u,idx],theta=theta)
        w=self.step(item,theta,STEPS)
        e,v=self.validation(item,w)
        item.update(rate=w,fit=e,valid=v,regularizer=v*0.+FLOOR)
        chosen=(v.log()+.30*e.log()).argmin(1)
        best=self.choose(item,chosen)
        best["law"]=idx[u[:,0],chosen]
        w=self.step(best,best["rate"],ADJUST,False)
        best["rate"]=w
        # Reuse the same response calculation after exposing only the
        # first three law coordinates to its diagnostic stack.
        result=self.record(best,q)
        return (*result,length/w[:,0,3])

    def record(self,item,q):
        z,v=m.Basis.predict(self,item,q,refine=0)
        ix=item["law"][:,None].expand_as(v[...,0])
        return z,torch.cat((v,ix[...,None]),-1)


class Single(Warp,m.Basis):pass
class Pair(Warp,a.Second):pass


@lru_cache(None)
def basis(g,device,length,pair):
    return (Pair if pair else Single)(g,device,length)


def estimate(h,q,g,l,pair):
    model=basis(g,h.device,l,pair)
    modes=a.MODES if pair else s.MODE
    choices=tuple(range(len(a.FORMS)if pair else 4))
    return model.adapt(h,q,modes,choices,l)
