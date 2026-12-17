"""Separate spatial continuation of the common field from driver contrasts."""
from .patches import candidates,project,simplex
from .kernel import system
import numpy as np


def tensors(s,q,y,pr,omit,loo):
    # Integrated field average is a third spatial alternative. When leaving
    # one site out it must not contain the omitted measurement either.
    A=project(s,q,y,omit)
    shared=(y*s['w'][...,None]).sum(1)
    if omit:
        # This mode is only used with aligned reference coordinates.
        if not np.all(s['q']==s['q'][0]):raise ValueError('expect shared coordinates')
        ix=(q[0,:,None,:]==s['q'][0,None,:,:]).all(-1).argmax(1)
        w=s['w'][:,ix,None]
        shared=(shared[:,None]-w*y[:,ix])/(1-w)
    else:
        shared=shared[:,None]
    maps=[*A,np.broadcast_to(shared,A.shape[1:])]
    n,b,c=len(pr),len(q),y.shape[-1]
    uniform=(1.-np.eye(b))/(b-1) if loo else np.ones((b,len(y)))/len(y)
    full,base=[],[]
    for x in maps:
        aligned=x.reshape(b,len(y),-1)
        base.append((uniform[:,None]@aligned).reshape(b,q.shape[1],c))
        full.append((pr.transpose(1,0,2)@aligned).transpose(1,0,2).reshape(n,b,q.shape[1],c))
    return np.stack(base),np.stack(full)


def prepare(s,z,sites,omit):
    if 'y' in z:raise ValueError('forbidden label')
    y=s['y'].astype(float)
    mu=y[s['w']>0].mean(0)
    sd=np.maximum(y[s['w']>0].std(0),1.e-7)
    y=(y-mu)/sd
    bank=candidates(s,z,sites)
    lo,pr=map(np.stack,zip(*(system(g,h,l) for _,g,h,l in bank)))
    idx=np.linspace(0,y.shape[1]-1,min(48,y.shape[1]),dtype=int)
    w=s['w'][:,idx]
    w=w/w.sum(1,keepdims=True)
    b,p=tensors(s,s['q'][:,idx],y,lo,omit,True)
    return y,mu,sd,pr,b,p,y[:,idx],w


def predictors(b,p,split):
    # Both controls include a uniform predictor and may discard driver
    # variation altogether. In the split model a zero contrast permits this.
    if split:
        return np.concatenate((b,np.zeros_like(b[:1]),(p-b[:,None]).reshape(-1,*b.shape[1:])))
    return np.concatenate((b,p.reshape(-1,*b.shape[1:])))


def fit(b,p,target,w,arm):
    decoupled=arm=='split'
    F=predictors(b,p,decoupled)
    m,n,l,c=F.shape
    boundary=len(b)
    if decoupled:
        F[:boundary]-=target
    else:
        F-=target
    E=(F*np.sqrt(w[None,:,:,None])).transpose(3,0,1,2).reshape(c,m,n*l)
    G=E@E.transpose(0,2,1)/n
    if arm in ('per_channel','global'):
        loss=G.diagonal(axis1=-2,axis2=-1)
        choice=loss.argmin(1) if arm=='per_channel' else np.full(c,loss.sum(0).argmin())
        return np.eye(m)[choice].T
    groups=[slice(0,boundary),slice(boundary,None)] if decoupled else [slice(None)]
    # Solve the two simplex blocks jointly. Centering is blockwise and
    # preserves differences within each block even at rank deficiency.
    # Start from the identical, strongest individual support predictor in
    # each channel. In both formulations its field is feasible exactly.
    joint=predictors(b,p,False)-target
    loss=((joint**2)*w[None,:,:,None]).sum((1,2))
    idx=loss.argmin(0)
    if not decoupled:
        init=np.eye(m)[idx].T
    else:
        init=np.zeros((m,c))
        ch=np.arange(c)
        baseline=np.where(idx<boundary,idx,(idx-boundary)//len(p[0]))
        init[baseline,ch]=1.
        init[np.where(idx<boundary,boundary,idx+1),ch]=1.
    center=np.ones_like(init)
    for sl in groups:center[sl]/=len(center[sl])
    linear=np.einsum('cij,jc->ic',G,center)
    H=G.copy()
    for sl in groups:
        H[:,:,sl]-=H[:,:,sl].mean(2,keepdims=True)
        H[:,sl,:]-=H[:,sl,:].mean(1,keepdims=True)
        linear[sl]-=linear[sl].mean(0,keepdims=True)
    rate=1./np.maximum(np.abs(H).sum(2).max(1),1.e-15)
    a=v=best=init.copy()
    score=lambda v: (np.einsum('cij,jc->ic',G,v)*v).sum(0)
    value=score(init)
    for i in range(320 if arm=='stack320' else 160):
        z=v-rate*(np.einsum('cij,jc->ic',H,v)+linear)
        for sl in groups:
            z[sl]=simplex(z[sl,:,None])[:,:,0]
        v=z+(z-a)*(i/(i+3.))
        a=z
        cost=score(a)
        best=np.where((cost<value)[None],a,best)
        value=np.minimum(value,cost)
    a=best
    for sl in groups:
        if not np.allclose(a[sl].sum(0),1.) or a[sl].min()<0:raise ValueError('invalid weights')
    return a


def evaluate(s,z,sites,arms,omit_site=False):
    import time
    t=time.perf_counter()
    y,mu,sd,pr,b,p,target,w=prepare(s,z,sites,omit_site)
    common=time.perf_counter()-t
    models={}
    for a in arms:
        t=time.perf_counter()
        coef=fit(b,p,target,w,a)
        models[a]=[coef,[],time.perf_counter()-t]
    for start in range(0,len(z['q']),64):
        t=time.perf_counter()
        q=z['q'][start:start+64]
        b,p=tensors(s,q,y,pr[:,start:start+len(q)],False,False)
        common+=time.perf_counter()-t
        for a in arms:
            t=time.perf_counter()
            coef,parts,_=models[a]
            X=predictors(b,p,a=='split')
            parts.append(np.einsum('kbnc,kc->bnc',X,coef)*sd+mu)
            models[a][2]+=time.perf_counter()-t
    for a,(coef,parts,extra) in models.items():
        t=time.perf_counter()
        out=np.concatenate(parts)
        extra+=time.perf_counter()-t
        yield str(a),out,dict(common=common,extra=extra,seconds=common+extra,
            models=len(coef),active=int((coef.max(1)>1.e-8).sum()))
