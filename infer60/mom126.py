"""Direct displacement reconstruction of unobserved response moments.

The 33-to-16 query covariance uses lags not measurable in the present
packet. Use exact pooling of translated pairs in the historical geometry
with or without rotation and reflection. Condition on the centered
increment and on the residual midpoint, without extrapolating a wavelength.
"""
from functools import lru_cache
import numpy as np,torch
from . import cov79 as cv,rank125 as r,generator81 as gen,shell75 as shell
from . import layout74 as l
from .passage import difference
from .design80 import rms,ctr,unit
from .bridge89 import cast

EPS=1.e-60
SYMMETRY=("directed","square","radial")
INPUTS=("Single","Joint","Reversed","NoOdd","Early","Shrink","Strong","VeryStrong",
        "Double","Even","Neutral","Weighted","Late","Large","Support","Damped")
ARMS=tuple(t+"_"+k for t in SYMMETRY for k in INPUTS)
SIGNALS=tuple(t+"_"+k for t in SYMMETRY for k in ("quality","removed","cross"))
LAMBDA=(.08,.35,1.6,7.)
T=lambda z:z.transpose(-1,-2)


def lagtable(q,h,kind):
    # Sparse row averages of historical cross products indexed by the exact
    # ordered displacement. A query row includes both measured and hidden sites.
    dictionary={}
    at=lambda t:dictionary.setdefault(r.ident(t,kind),len(dictionary))
    a=np.array([at(t)for t in (q[:,None]-q[None]).reshape(-1,2)])
    n=len(dictionary)
    b=np.array([at(t)for t in (h[:,None]-h[None]).reshape(-1,2)])
    counts=np.bincount(b,minlength=len(dictionary))
    assert np.all(counts[:n]>0)
    return a,b,counts.clip(min=1)


class Pairs:
    def __init__(self,g,device,kind):
        hist=cv.offsets(g)[0]
        q=np.vstack((hist[:33],np.array(l.CORE)))
        a,b,w=lagtable(q,hist,kind)
        make=lambda z:torch.as_tensor(z,device=device)
        self.freq=make(w).double()
        self.scatter=make(b).long()
        self.lookup=make(a).long()
        self.H=make(difference(33))
        self.P=make(np.eye(16)-1./16.)
        self.eye=make(np.eye(32))
        self.lam=make(np.array(LAMBDA))

    def pool(self,z):
        y=z.flatten(-2)
        out=y.new_zeros((*y.shape[:-1],len(self.freq)))
        out.scatter_add_(-1,self.scatter.expand_as(y),y)
        return (out/self.freq).index_select(-1,self.lookup).unflatten(-1,(49,49))

    def estimate(self,m,d):
        # Robust pooled covariance for a *centered* exterior field.
        # Projecting temporal offsets per window can bias individual lags.
        left=torch.stack((d,m),1)
        right=torch.stack((d,m),1)
        joint=torch.einsum("bcij,bdik->bcdjk",left,right)/d.size(1)
        C=self.pool(joint)
        C=.5*(C+C.transpose(1,2).transpose(-1,-2))
        h=self.H
        V=h@C[...,:33,:33]@h.T
        W=self.P@C[:,0,:,33:,:33]@h.T
        R=self.P@C[:,0,0,33:,33:]@self.P
        # Pooling can break PSD. Orthogonally project the joint matrix of
        # 32 increment, 32 midpoint contrasts and 16 responses onto PSD.
        A=V.transpose(2,3).flatten(1,2).flatten(-2)
        B=W.transpose(1,2).flatten(-2)
        G=torch.cat((torch.cat((A,T(B)),-1),torch.cat((B,R),-1)),1)
        eig,S=torch.linalg.eigh(.5*(G+T(G)))
        q=eig.clamp_min(0.)
        removed=(-eig).clamp_min(0.).sum(-1)/q.sum(-1).clamp_min(EPS)
        C=(S*q[:,None])@T(S)
        gram=C[:,:32,:32]
        cross=C[:,:32,32:64]
        right=C[:,32:64,32:64]
        Y=C[:,64:,:32]
        V=C[:,64:,32:64]
        hidden=C[:,64:,64:]
        return gram,cross,right,Y,V,hidden,removed

    def maps(self,m,d):
        gram,cross,right,Y,V,hidden,clip=self.estimate(m,d)
        E=self.eye
        ridge=E*self.lam[:,None,None]
        inv=torch.linalg.inv(gram[:,None]+ridge)
        w=Y[:,None]@inv
        z=T(cross)[:,None]@inv
        conditional=right[:,None]-z@cross[:,None]+ridge
        corr=(V[:,None]-w@cross[:,None])@torch.linalg.inv(conditional)
        sig=hidden[:,None]-w@T(Y)[:,None]
        remainder=sig-corr@T(V[:,None]-w@cross[:,None])
        trace=lambda z:z.diagonal(dim1=-2,dim2=-1).sum(-1)
        den=trace(hidden).clamp_min(EPS)
        quality=(1.-trace(remainder)/den[:,None]).clamp(0.,1.)
        odd=(V-Y@cross).square().mean((-1,-2)).sqrt()
        return w,corr,z,quality,clip,odd

    def query(self,m,d,u,v):
        w,corr,z,quality,clip,odd=self.maps(m,d)
        x=unit(v)@self.H.T
        mid=unit(u)@self.H.T
        def act(F,z):return torch.einsum("bdij,btj->btdi",F,z)
        base=act(w,x)
        step=act(corr,mid)
        even=base-act(corr@z,x)
        joint=even+step
        reverse=even-step
        prior=quality[:,None,:,None]
        full=.7*joint[:,:,1]+.3*base[:,:,1]
        output=torch.stack((base[:,:,1],joint[:,:,1],reverse[:,:,1],even[:,:,1],joint[:,:,0],
               base[:,:,0],joint[:,:,2],joint[:,:,3],base[:,:,2],base[:,:,3],
               .5*(base[:,:,0]+joint[:,:,1]),full,joint.mean(-2),.75*base[:,:,1]+.25*joint[:,:,2],
               (joint*prior).mean(-2),.25*full),2)
        return cast(output*rms(v)[...,None,None],rms(v)[...,None],1.55),quality[:,1],clip,odd


@lru_cache(None)
def model(g,device,kind):return Pairs(g,device,kind)


def normalize(x):
    scale=rms(x)
    return x/(scale+.04*scale.mean(1,True))[...,None]


def estimate(h,q,g):
    m,d=gen.moments(h,g)
    a,y=gen.packet(q,g)
    m,d=ctr(m),ctr(d)
    u,v=ctr(a),ctr(y)
    res=[]
    stats=[]
    for key in SYMMETRY:
        v0,s,t,w=model(g,q.device,key).query(normalize(m),normalize(d),u,v)
        res.append(v0)
        stats.extend((s,t,w))
    fields=torch.cat(res,2)
    evidence=torch.stack(stats,1)
    assert fields.isfinite().all()and evidence.isfinite().all()
    return fields,evidence


def run(h,q,g,batch=24):
    return tuple(map(torch.cat,zip(*(estimate(a,b,g)for a,b in zip(h.split(batch),q.split(batch))))))
