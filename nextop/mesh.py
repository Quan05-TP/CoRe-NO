"""Frozen geometric continuation for shared meshes driven by a single trace.

Interface: applicable(train), Mesh(train, mode)(public_without_y). Fitting
and the small geometric operators run in CPU float64. Inputs and outputs can
reside on CPU or CUDA. All learned quantities are state_dict buffers. There
is no model parameter, task identifier or target-label path.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import cdist

from fieldcv import geometry_response as op


MODES = ('geometry','dual','linear')
PUBLIC = set('x xm q w sx sy mask ctx cm tm ymean ystd smean sstd'.split())


def _require(ok,reason):
    if not ok:
        raise ValueError(reason)


def _array(t):
    return t.detach().cpu().numpy()


def _layout(d):
    """Never use labels, their scales or task IDs for dispatch."""
    _require(not any(d[k].numel() for k in ('sx','sy','mask')),'sensor data forbidden')
    x,q,xm,w,cm = (_array(d[k]) for k in ('x','q','xm','w','cm'))
    n = len(x)
    _require(n>0 and x.ndim==q.ndim==3 and x.shape[-1]==8 and q.shape[-1]==2
             and len(q)==n and xm.shape==x.shape[:2] and w.shape==q.shape[:2]
             and cm.shape==(n,4) and xm.dtype==cm.dtype==np.bool_,'bad panel dimensions')
    _require(np.isfinite(w).all() and np.all(w>=0) and (cm==cm[0]).all() and cm[0].any(),
             'bad weights or channels')
    count = xm.sum(1)
    _require(count[0]>=6 and (count==count[0]).all(),'incomplete traces')
    x = x[xm].reshape(n,count[0],8).astype(float)
    _require(np.isfinite(x).all() and np.all(np.diff(x[:,:,0],axis=1)>0.)
             and np.allclose(x[:,:,1],x[:1,:1,1],rtol=0.,atol=1e-7)
             and np.allclose(x[:,:,0],x[:1,:,0],rtol=0.,atol=1e-7),'expected shared monotone traces')
    keep = w>0
    count = keep.sum(1)
    _require(count[0]>0 and (count==count[0]).all(),'incomplete point cloud')
    cloud = q[keep].reshape(n,count[0],2).astype(float)
    _require(np.isfinite(cloud).all() and np.array_equal(cloud,np.broadcast_to(cloud[0],cloud.shape)),
             'shared query cloud required')
    return x,cloud[0],keep,np.flatnonzero(cm[0])


def applicable(train):
    """Dispatch is a property of the observed layout alone."""
    try:
        x,q,_,_ = _layout(train)
        return len(x)>=4 and len(q)>=4 and len(q)==len(np.unique(q,axis=0))
    except (ValueError,KeyError,TypeError,IndexError,AttributeError):
        return False


def _trace(x,use_end):
    v = x[:,:,2:]
    level = np.where(use_end,v[:,-1],v.mean(1))
    lags = []
    for fraction in (1./12.,2./12.,3./12.):
        k = max(1,round(v.shape[1]*fraction))
        windows = (v[:,-k-1:],v[:,-2*k-1:-k])
        lags.append([(u[:,1:]+u[:,:-1]).mean(1)*.5 for u in windows])
    return np.stack([level,*np.mean(lags,axis=0)],axis=-1)


def _trace_fit(x):
    """Fit the normalization and lag selection of op.memory_basis once."""
    endpoint = x[:,-1,2:].std(0)>1.e-6
    a = _trace(x,endpoint)
    center,scale,cols = [],[],[]
    for j in range(a.shape[1]):
        level = a[:,j,0]
        if level.std()<1.e-6:
            continue
        b = a[:,j]-a[:,j].mean(0)
        energy = np.square(b).sum(0)
        align = np.square((b[:,:1]*b[:,1:]).sum(0))
        dynamic = (energy[1:]-align/energy[0]).clip(0.).sum()>1.e-3*energy[0]
        if dynamic:
            cols.extend((3*j,3*j+1,3*j+2))
            center.extend([0.]*3)
            scale.extend([max(float(np.abs(level).mean()),1.e-8)]*3)
        else:
            cols.append(3*j)
            center.append(level.mean())
            scale.append(level.std())
    return dict(endpoint=endpoint,cols=np.array(cols,dtype=np.int64),center=np.array(center),
                scale=np.array(scale)*np.sqrt(max(1,len(set(j//3 for j in cols)))))


def _basis(x,state,linear):
    v = _trace(x,state['endpoint']).reshape(len(x),-1)[:,state['cols']]
    a = np.column_stack((np.ones(len(x)),(v-state['center'])/state['scale']))
    i,j = np.triu_indices(a.shape[1])
    if linear:
        i,j = i[:a.shape[1]],j[:a.shape[1]]
    return a[:,i]*a[:,j]*np.sqrt(1.+(i!=j))


def _geometry(F,Y,w):
    """Shared sites make every site Gram matrix identical."""
    lam = .001
    H = F.T@F
    eye = np.eye(len(H))
    template = np.empty((F.shape[1],*Y.shape[1:]))
    w = w/w.sum()
    for j in range(Y.shape[2]):
        y = Y[:,:,j]
        b = y.mean(0)
        floor = max(.1*np.mean(b*b),1.e-16)
        for _ in range(8):
            wt = w/np.maximum(b*b,floor)
            rhs = F.T@(y@(wt*b))
            u = np.linalg.solve((wt*b*b).sum()*H+lam*eye,rhs)
            f = F@u
            b = (f@y)/max(f@f,1.e-10)
        template[:,:,j] = u[:,None]*b
    rhs = F.T@Y.reshape(len(Y),-1)+lam*template.reshape(len(H),-1)
    return np.linalg.solve(H+lam*eye,rhs).reshape(template.shape)


def _ridge(F,Y,w):
    """SVD ridge PRESS, algebraically equivalent to the dual in same_prior.

    With H the ridge hat matrix, each held-out residual is (Y-HY)/(1-Hii).
    Singular values avoid solving a separate n-by-n system per regularizer.
    """
    u,s,vt = np.linalg.svd(F,full_matrices=False)
    y = Y.reshape(len(F),-1)
    proj = u.T@y
    grid = np.array([1.e-5,1.e-4,1.e-3,1.e-2,.1,1.])
    losses,coeffs = [],[]
    for lam in grid:
        a = s/(s*s+lam)
        h = a*s
        lever = 1.-(u*u)@h
        residual = (y-(u*h)@proj)/lever.clip(1.e-15)[:,None]
        losses.append(w@np.square(residual.reshape(Y.shape)).sum(0))
        coeffs.append(((vt.T*a)@proj).reshape(F.shape[1],*Y.shape[1:]))
    best = np.argmin(losses,axis=0)
    return np.stack([coeffs[i][:,:,j] for j,i in enumerate(best)],axis=2),grid[best]


def _fit(x,q,y,mode):
    order = np.lexsort((q[:,1],q[:,0]))
    q,y = q[order],y[:,order]
    inv = np.broadcast_to(np.arange(len(q)),y.shape[:2])
    mu = y.mean(0)
    laws = op.support_laws({'y':y},q,inv,mu)
    radius = np.linalg.norm(q-.5,axis=1)
    w = np.exp(-np.minimum((radius/.35)**6,25.))
    quadratic = op.coupling({'y':y},inv,w,laws['linear'])
    state = _trace_fit(x)
    F = _basis(x,state,mode=='linear')
    weights = np.exp(-np.minimum((radius/.32)**6,25.))
    if mode=='geometry':
        coef,ridge = _geometry(F,y,weights),np.full(y.shape[-1],.001)
    else:
        coef,ridge = _ridge(F,y,weights)
    _require(np.isfinite(coef).all(),'non-finite fitted response')
    return dict(state,q=q,coef=coef,mu=mu,ridge=ridge,linear=laws['linear'],
                active=laws['active'],reflection=laws['reflection'],quadratic=quadratic,
                amplitude=laws['lift'] & (y>=0).all((0,1)),axis=np.array(laws['axis']),
                radial=np.clip((laws['radial_r2']-.35)/.30,0.,1.))


def _spatial(state,z):
    """Build the shared, label-free geometry maps once per query cloud."""
    q,mu,linear = state['q'],state['mu'],state['linear']
    geo = op.gap_evidence(z)
    a,b = q*2.-1.,z*2.-1.
    axis = 1-geo['axis'] if geo is not None else int(state['axis'])
    odd = state['reflection'][axis]<-.25
    single = (mu>=0.).all(0)|(mu<=0.).all(0)
    if geo is not None:
        aa,bb = op.coordinates(q,geo),op.coordinates(z,geo)
        width = geo['right']-geo['left']
        pos = bb[:,0]
        before = pos<=.5*(geo['left']+geo['right'])
        distance = np.maximum(geo['left']-pos,pos-geo['right']).clip(0.)
    maps = np.zeros((len(linear),len(z),len(q)))
    for j in range(len(linear)):
        if state['radial'][j]>=1.:
            continue
        use = state['active'][:,j].copy()
        if use.sum()<4:
            use[:] = True
        src = a[use]
        spacing = np.median(np.partition(cdist(src,src),1,axis=1)[:,1])
        length = (1. if odd[j] else (2.5 if single[j] else 1.75))*spacing
        limit = .65 if single[j] else np.max(np.abs(b))
        kernel = op.mirror_map(src,b,axis,odd[j],float(np.clip(length,.2,max(.2,limit))))
        if geo is not None and linear[j]:
            taper = np.where(before,3. if odd[j] else 1.,2.5 if single[j] else 1.)
            kernel *= np.tanh(taper*distance/width)[:,None]
        maps[j][:,use] = kernel
    return maps,(aa,bb,geo) if geo is not None else None


def _extend(s,z,fields,cache):
    maps,gap = cache
    base = op.core_continuation(s['q'],z,fields,s['amplitude'])
    pred = np.einsum('nsj,jqs->nqj',fields,maps,optimize=True)
    linear = s['linear']
    if gap is not None and linear.any():
        aa,bb,geo = gap
        fluid = s['active'][:,linear].all(1)
        mu = s['mu'][fluid]
        for j in np.flatnonzero(s['quadratic'] & (s['radial']<1.)):
            candidate,_ = op.head_mode(aa[fluid],bb,fields[:,fluid][:,:,linear],fields[:,fluid,j],
                                       geo,check=(mu[:,linear],mu[:,j]))
            if candidate is not None:
                pred[:,:,j] = candidate
    return s['radial']*base+(1.-s['radial'])*pred


class Mesh(nn.Module):
    """Analytic fit. Each forward must include every query of each target."""
    applicable = staticmethod(applicable)

    def __init__(self,train,mode='geometry'):
        super().__init__()
        _require(mode in MODES and applicable(train),'unsupported mesh or mode')
        self.mode = mode
        x,q,keep,channels = _layout(train)
        mean,sd = (_array(train[k])[:,channels].astype(float) for k in ('ymean','ystd'))
        _require((mean==mean[0]).all() and (sd==sd[0]).all() and (sd>0.).all(),
                 'training scales must be shared')
        y = _array(train['y'])[keep].reshape(len(x),len(q),4)[:,:,channels].astype(float)
        y = y*sd[:,None]+mean[:,None]
        # Cancel only numerical zeros from float32 whitening. A tiny spurious
        # sign changes which channel satisfies the amplitude hypothesis.
        eps = torch.finfo(train['y'].dtype).eps
        tol = 4.*eps*(np.abs(mean[0])+sd[0])
        y = np.where(np.abs(y)<=tol,0.,y)
        _require(np.isfinite(y).all(),'invalid training labels')
        state = _fit(x,q,y,mode)
        state.update(channels=channels,offset=mean[0],sd=sd[0],grid=x[0,:,:2])
        for name,value in state.items():
            self.register_buffer(name,torch.from_numpy(np.array(value,copy=True,order='C')))
        self._cache = self._state = None

    def _load_from_state_dict(self,*args,**kwargs):
        self._cache = self._state = None
        super()._load_from_state_dict(*args,**kwargs)

    @torch.no_grad()
    def forward(self,public):
        _require(set(public)==PUBLIC,'expected public inputs without target labels')
        x,z,keep,channels = _layout(public)
        if self._state is None:
            self._state = {k:_array(v) for k,v in self.named_buffers()}
        s = self._state
        _require(np.array_equal(channels,s['channels']) and x.shape[1]==len(s['grid']) and
                 np.allclose(x[:,:,:2],s['grid'],rtol=0.,atol=1.e-7),'incompatible trace or channel layout')
        if self._cache is None or not np.array_equal(self._cache[0],z):
            self._cache = (z.copy(),_spatial(s,z))
        features = _basis(x,s,self.mode=='linear')
        fields = np.einsum('nf,fsj->nsj',features,s['coef'],optimize=True)
        value = _extend(s,z,fields,self._cache[1])
        value = (value-s['offset'])/s['sd']
        _require(np.isfinite(value).all(),'non-finite prediction')
        out = np.zeros((*keep.shape,4),dtype=np.float32)
        i,j = np.nonzero(keep)
        out[i[:,None],j[:,None],channels] = value.reshape(-1,len(channels))
        return torch.from_numpy(out).to(public['x'])
