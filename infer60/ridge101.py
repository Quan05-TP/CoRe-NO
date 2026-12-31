"""Infer a moving spatial profile on a folded one-dimensional coordinate.

The history fixes the distribution of admissible shapes and the current
packet provides a likelihood for arrival shifts between opposing sides.
There is no dependence on a particular PDE, the clock or the run name.
Use the measured increment and the nine available lagged increments.
"""
from functools import lru_cache
import numpy as np
import torch
from . import generator81 as gen, layout74 as geo, shell75 as s
from .passage import difference,factor
from .design80 import rms,ctr

SCALES=(.70,1.23,2.1,3.6,6.3,11.,19.,32.)
CURVATURE=(-.033,0.,.033)
SPEED=(-3.2,-1.4,-.5,0.,.5,1.4,3.2)
NOISE=(.00015,.027)
ANGLE=24
D=torch.double
PANEL=("Conditional","Free","NoLag","Reflect","Neighbor","Axis","Planar","Range",
       "Full","Self","Flat","ConditionalMean","Static","Current","NoHistory","Recall",
       "Coherent","Smooth","Narrow","Travel","Fold","JustDirection","Weak","Circle")
NAMES=tuple(k+"101"for k in PANEL)
FEATURES=("gain","bend","motion","direction","energy","risk","length","speed","axis",
          "pulse","sign","roughness","excess","variance","compete","purity")


def grids():
    e,r,t,h,u=np.meshgrid(SCALES,CURVATURE,np.arange(ANGLE)*np.pi/ANGLE,SPEED,NOISE,
                              indexing="ij")
    return np.stack([x.ravel()for x in (e,r,t,h,u)],-1)


def covariance(g,params):
    current=s.sensor(g,0)[0]+.5
    target=np.asarray(geo.CORE)+.5
    past=current[:9]
    pts=np.vstack((current,past,target))
    ell,r,angle,velocity,noise=params.T
    axis=np.stack((np.cos(angle),np.sin(angle)),-1)
    normal=axis@pts.T
    across=axis[:,::-1]*np.array([-1.,1.])@pts.T
    z=normal+r[:,None]*across**2
    delta=np.r_[np.zeros(33),np.ones(9),np.zeros(16)]
    z+=velocity[:,None]*delta
    # Each coordinate curve carries a stationary 1D Gaussian process and
    # slowly decorrelates along directions transverse to its propagation.
    def sq(v):return (v[:,:,None]-v[:,None,:])**2
    weight=np.exp(-.5*(sq(z/ell[:,None])+sq(across/(7.*ell[:,None]+16.))))
    td=(delta[:,None]-delta)**2
    d=np.linalg.norm(pts[:,None]-pts[None],axis=-1)
    screen=np.exp(-.5*(d/ell[:,None,None])**2)
    weight=.982*weight*np.exp(-.004*td)+.018*screen*np.exp(-.31*td)
    j=np.arange(42)
    weight[:,j,j]+=noise[:,None]
    return weight


def maps(g):
    d=np.zeros((32+8+16,58))
    d[:32,:33]=difference(33)
    d[32:40,33:42]=difference(9)
    d[40:,42:]=np.eye(16)-1./16.
    params=grids()
    data=[]
    for j in range(0,len(params),256):
        x=covariance(g,params[j:j+256])
        A=d@x@d.T
        W,L,F,S=factor(A,40)
        P=W.transpose(0,2,1)@W
        I=np.r_[np.arange(32),np.arange(40,56)]
        H,Q,G,T=factor(A[:,I][:,:,I],32)
        V=H.transpose(0,2,1)@H
        cross=A[:,40:,40:].diagonal(axis1=1,axis2=2).mean(-1)
        remaining=S.diagonal(axis1=1,axis2=2).mean(-1)
        alone=T.diagonal(axis1=1,axis2=2).mean(-1)
        assert (remaining>=-1.e-10).all()and (remaining<=alone+1.e-10).all()
        data.append((P,L,F,V,Q,G,cross,remaining,alone))
    values=[np.concatenate(v)for v in zip(*data)]
    return params,values


class Profile:
    def __init__(self,g,device):
        self.g=g
        params,values=maps(g)
        self.k=len(params)
        p=lambda z:gen.tensor(z,device)
        self.dt=p(difference(33).T)
        self.dl=p(difference(9).T)
        def mul(x):return p(x.reshape(self.k,-1).T)
        def pre(x):return p(x.transpose(2,0,1).reshape(x.shape[2],-1))
        self.P,self.L,self.F,self.V,self.Q,self.G,self.prior_var,self.rem,self.alone=(
              fn(z)for z,fn in zip(values,(mul,p,pre,mul,p,pre,p,p,p)))
        theta,u,a,h,eps=p(params).unbind(-1)
        self.ell=theta
        self.u=u
        self.h=h
        self.sign=(h>0.).double()-(h<0.).double()
        self.dist=torch.stack((a.cos(),a.sin()),-1)
        self.dir=torch.stack(((2*a).cos(),(2*a).sin()),-1)
        self.prior=-1.1*(u!=0.).double()-.6*(h!=0.).double()-.22*(eps<.01).double()
        B=np.arange(len(params)).reshape(len(SCALES),len(CURVATURE),ANGLE,len(SPEED),len(NOISE))
        self.rev=torch.as_tensor(B[:,:,:,::-1].ravel().copy(),device=device)
        self.iso=torch.as_tensor(B[:,:,:,3:4].repeat(len(SPEED),axis=3).ravel(),device=device)
        self.mp=(theta.log(),h.abs(),eps)

    def process(self,h,q):
        old,_=geo.gather(h,self.g)
        b=torch.cat((old[:,:,0],q),1)
        a,v=gen.packet(b,self.g)
        lag=b[...,9:18].double()-b[...,:9].double()
        x=ctr(v)@self.dt
        y=ctr(lag)@self.dl
        def likelihood(t,prec,det):
            ov=(t[...,None]*t[...,None,:]).flatten(-2)
            power=t.square().sum(-1,True)
            sc=(ov@prec).clamp_min(1.e-60)
            raw=-.5*(det+t.size(-1)*(sc/power.clamp_min(1.e-60)).log())
            raw=torch.where(power>1.e-51,raw-raw.amax(-1,True),raw*0.)
            return raw.clamp_min(-250.),sc/t.size(-1)
        q0=torch.cat((x,y),-1)
        ll,chi=likelihood(q0,self.P,self.L)
        spatial,chi0=likelihood(x,self.V,self.Q)
        T=q0.size(1)
        mask=torch.arange(T,device=q0.device)[:,None]//5!=torch.arange(20,device=q0.device)[None]//5
        wt=mask.double()/mask.sum(-1,True)
        past=wt@ll[:,:20].clamp_min(-70.)
        share=wt@spatial[:,:20].clamp_min(-60.)
        free=.70*ll+self.prior
        stored=free+.33*past
        alone=.72*spatial+self.prior
        pooled=alone+.31*share
        view=lambda v,s:v.masked_fill(s,-torch.inf)
        plane=view(stored,self.u!=0.)
        shift=view(stored,self.h==0.)
        speed=view(stored,self.h!=0.)
        fold=view(stored,self.u==0.)
        rapid=view(free,self.ell>6.4)
        probs=torch.stack((stored,free,plane,shift,speed,fold,rapid,
                            .36*ll+.38*past+self.prior, .93*ll+self.prior),-2).softmax(-1)
        std=probs[:,:,0]
        now=(q0@self.F).unflatten(-1,(self.k,16))
        lag0=(x@self.G).unflatten(-1,(self.k,16))
        V=probs@now
        W=probs@lag0
        def mean(p,x=now):return torch.einsum("btk,btkd->btd",p,x)
        flip=mean(std.index_select(-1,self.rev))
        offset=mean(std,lag0)
        local=mean(alone.softmax(-1),lag0)
        coherent=mean(pooled.softmax(-1),lag0)
        H=mean((.48*ll+.20*share+self.prior).softmax(-1))
        hist=mean((.29*past+self.prior).softmax(-1))
        average=mean((.74*ll+.28*share+self.prior).softmax(-1))
        front=mean((.90*ll+.10*past+self.prior).softmax(-1))
        survey=V[:,:,0]
        effect=survey-offset
        out=torch.stack((survey,V[:,:,1],offset,flip,coherent,W[:,:,2],V[:,:,2],W[:,:,0],
              average,local,H,front,V[:,:,4],W[:,:,1],V[:,:,8],hist,V[:,:,7],W[:,:,7],
              V[:,:,6],V[:,:,3],V[:,:,5],effect,offset+.4*effect,W[:,:,5]),2)
        scale=rms(ctr(v))
        out=ctr(out)*(1.6*scale[...,None]/rms(ctr(out))).clamp_max(1.)[...,None]
        Z=torch.logsumexp
        movement=Z(stored,-1)-Z(speed,-1)
        bend=Z(stored,-1)-Z(plane,-1)
        projection=std@self.dir
        travel=(std*self.h)@self.dist
        prior=(std*chi)@self.prior_var
        after=(std*chi)@self.rem
        post=(std*rms(now-survey[:,:,None]).square()).sum(-1)
        signal=rms(survey)/scale
        stability=(std*std.index_select(-1,self.rev)).sqrt().sum(-1)
        dt=rms(ctr(lag))/scale
        change=rms(effect)/scale
        extra=rms(survey-flip)/scale
        var=prior.clamp_min(1.e-52)
        report=torch.stack((movement,bend,*[torch.linalg.vector_norm(v,dim=-1)for v in
            (travel,projection)],signal,(after+post)/var,std@self.mp[0],std@self.mp[1],
            std@self.mp[2],dt,stability,change,extra,after/var,post/var,std.amax(-1)),-1)
        assert out.size(2)==len(NAMES)and report.size(-1)==len(FEATURES)
        assert out.isfinite().all()and report.isfinite().all()
        return out,report


@lru_cache(None)
def model(g,device):
    return Profile(g,device)


def packet(h,q,g,batch=4):
    obj=model(g,h.device)
    return tuple(map(torch.cat,zip(*(obj.process(a,b)for a,b in zip(h.split(batch),q.split(batch))))))
