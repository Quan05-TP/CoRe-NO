"""Response continuation with inferred parity, order and drive clocks.

This branch is for aligned external time traces and common sparse supports.
It fits training fields in physical coordinates. The channel assignment
is inferred using only support-side order, parity and nonnegativity.
The spatial ansatz is conditional on an entire unlabelled coordinate cloud.
"""
import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn

from . import mesh
from fieldcv import geometry_response as op


def temporal(x,state):
    if int(state['driver'])<0:
        return mesh._basis(x,state,False)
    u=x[:,:,2+int(state['driver'])]/float(state['norm'])
    lag=np.linspace(1.,0.,u.shape[1])
    tau=.025*2.**np.arange(6)
    w=np.exp(-lag[None]/tau[:,None])
    clock=u@(w/w.sum(1,keepdims=True)).T
    v=.5*(u[:,1:]+u[:,:-1])
    s=np.cumsum(np.abs(v[:,::-1]),axis=1)[:,::-1]/v.shape[1]
    decay=np.exp(-np.pad(s,((0,0),(0,1)))[:,None]/tau[None,:,None])
    travel=(v[:,None]*np.diff(decay,axis=2)).sum(-1)+decay[:,:,0]*u[:,:1]
    short=mesh._trace(x,state['endpoint'])[:,int(state['driver']),1:]/float(state['norm'])
    g=np.column_stack((u[:,-1],clock,u.mean(1),travel,short))
    i,j=np.triu_indices(g.shape[1])
    return np.column_stack((np.ones(len(g)),g,.25*g[:,i]*g[:,j]))


def curl(points,q,length):
    """Mixed second derivatives of the Gaussian stream covariance."""
    def kernel(x,y):
        d=(x[:,None]-y)/length
        a,b=d.transpose(2,0,1)
        k=np.exp(-.5*(d*d).sum(-1))
        return np.block([[(1-b*b)*k,a*b*k],[a*b*k,(1-a*a)*k]])
    def reflect(x):
        return kernel(x,points)+kernel(x,points*[1.,-1.])*np.repeat([1.,-1.],len(points))
    return np.linalg.solve(reflect(points)+.04*np.eye(2*len(points)),reflect(q).T).T


def extension(s,z,cache):
    """Identify a possible gap and parity roles without reading query values."""
    _,gap=cache
    if gap is None:
        return None
    a,b,geo=gap
    linear=s['linear']
    odd=s['reflection'][1-geo['axis']]<-.25
    pos=(s['mu']>=0).all(0)
    roles=[np.flatnonzero(t) for t in (linear&odd,linear&~odd&~pos,linear&~odd&pos,s['quadratic'])]
    if any(len(t)!=1 for t in roles):
        return None
    tangent,normal,axial,pressure=(int(t[0]) for t in roles)
    support=s['active'][:,linear].all(1)
    front=support&(a[:,0]<geo['left'])
    rear=support&(a[:,0]>geo['right'])
    if front.sum()<4 or rear.sum()<3:
        return None
    points=a[s['active'][:,tangent]]
    spacing=np.median(np.partition(cdist(points,points),1,axis=1)[:,1])
    r=geo['extent']
    ell=r/np.sqrt(3.)
    length=max(ell,float(np.clip(spacing,.2,max(.2,abs(2*z-1).max()))))
    M=op.mirror_map(a[front],b,1,False,ell)
    envelope=lambda p: np.exp(-.5*(p[:,1]/r)**2)
    edge=envelope(b)-M@envelope(a[front])
    jet=np.linalg.norm(s['mu'][front][:,linear],axis=1).argmax()
    return (tangent,normal,axial,pressure,front,rear,edge,M,
            op.mirror_map(a[rear],b,1,False,r),curl(a[front],b,length),jet)


def propagate(s,z,fields,cache,info,source_term):
    y=mesh._extend(s,z,fields,cache)
    if info is None:
        return y
    t,n,v,p,front,rear,shape,M,N,P,jet=info
    a,b,g=cache[1]
    lo,hi,r=g['left'],g['right'],g['extent']
    x=b[:,0]
    before=x<.5*(lo+hi)
    layer=np.tanh((lo-x).clip(0.)/(hi-lo))
    u,w=fields[:,front],fields[:,rear]
    # The projection is of a slice. Continuity in 3D allows nonzero in-plane
    # divergence. A first-order flux contrast models an unmeasured derivative.
    src=.5*(w[:,:,v].mean(1,keepdims=True)-u[:,:,v].mean(1,keepdims=True))
    if not source_term:
        src[:]=0.
    vector=np.c_[u[:,:,n]-src*a[front,0],u[:,:,t]]
    y[:,before,n]=((vector@P[:len(z)].T+src*x)*layer)[:,before]
    axial=u[:,:,v]@M.T+u[:,:,v].max(1,keepdims=True)*shape
    back=(w[:,:,v]@N.T)*np.tanh(2.5*(x-hi).clip(0.)/(hi-lo))
    y[:,:,v]=np.where(before,axial*layer,back)
    anchored=u[:,:,p]@M.T+u[:,jet,p,None]*shape
    y[:,:,p]+=np.clip(-x/(.5*r),0.,1.)*(anchored-y[:,:,p])
    return y


class Continuity(nn.Module):
    """Conditional trace extension with a same-prior PRESS control."""
    def __init__(self,train,variant='Continuity'):
        super().__init__()
        s=mesh.Mesh(train)
        state={k:mesh._array(v) for k,v in s.named_buffers()}
        self.variant=variant
        x,q,keep,channels=mesh._layout(train)
        y=mesh._array(train['y'])[keep].reshape(len(x),len(q),4)[:,:,channels].astype(float)
        y=y*state['sd']+state['offset']
        y=y[:,np.lexsort((q[:,1],q[:,0]))]
        y=np.where(abs(y)<=4.*np.finfo('f4').eps*(abs(state['offset'])+state['sd']),0.,y)
        dynamic=state['cols'][state['cols']%3==1]//3
        # A single changing trace supports a well-defined normalized travel.
        driver=int(dynamic[0]) if len(dynamic)==1 and len(state['cols'])==3 else -1
        state.update(driver=np.array(driver),norm=np.array(1. if driver<0 else
                     max(np.abs(x[:,-1,driver+2]).mean(),1.e-8)))
        F=temporal(x,state)
        root=(~state['linear']) & (state['radial']>=.5)
        state['root']=root
        y[:,:,root]=np.sign(y[:,:,root])*np.sqrt(abs(y[:,:,root]))
        weight=np.exp(-np.minimum((np.linalg.norm(state['q']-.5,axis=1)/.32)**6,25.))
        if variant=='ContinuityPRESS':
            state['coef'],state['ridge']=mesh._ridge(F,y,weight)
        elif driver>=0:
            H=F.T@F
            ridge=np.where((y>=0.).all((0,1)),.0001,.001)
            state['ridge']=ridge
            state['coef']=np.stack([np.linalg.solve(H+lam*np.eye(len(H)),F.T@y[:,:,j])
                                    for j,lam in enumerate(ridge)],axis=2)
        # The original shared estimator is exactly the old fit if neither
        # the response order nor the temporal features changed.
        elif root.any():
            state['coef']=mesh._geometry(F,y,weight)
        for name,value in state.items():
            self.register_buffer(name,torch.from_numpy(np.array(value,copy=True,order='C')))
        self._cache=None

    def _load_from_state_dict(self,*args,**kwargs):
        self._cache=None
        super()._load_from_state_dict(*args,**kwargs)

    @torch.no_grad()
    def forward(self,public):
        mesh._require(set(public)==mesh.PUBLIC,'external-only packet required')
        x,z,keep,channels=mesh._layout(public)
        s={k:mesh._array(v) for k,v in self.named_buffers()}
        mesh._require(np.array_equal(channels,s['channels']) and
                      np.allclose(x[:,:,:2],s['grid'],rtol=0.,atol=1.e-7),'incompatible trace')
        if self._cache is None or not np.array_equal(self._cache[0],z):
            base=mesh._spatial(s,z)
            self._cache=z.copy(),base,extension(s,z,base)
        g=temporal(x,s)
        f=np.einsum('nf,fsj->nsj',g,s['coef'],optimize=True)
        f[:,:,s['root']]*=np.abs(f[:,:,s['root']])
        y=propagate(s,z,f,*self._cache[1:],self.variant!='NoFlux')
        y=(y-s['offset'])/s['sd']
        mesh._require(np.isfinite(y).all(),'nonfinite response')
        out=np.zeros((*keep.shape,4),np.float32)
        i,j=np.nonzero(keep)
        out[i[:,None],j[:,None],channels]=y.reshape(-1,len(channels))
        return torch.from_numpy(out).to(public['x'])
