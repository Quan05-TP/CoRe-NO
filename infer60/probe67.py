"""Value of a measurement when propagation itself is uncertain.

The 48 optional observations are reduced to two directional moments for
design only. Both the reader and all baselines still get the full purchase.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from reach53.aperture import GAPS,design,N,COMMON
from .transfer67 import COUNT,READ,TARGET,kernels,NUGGET,weights,_catalog

D=2
P=COMMON
ACTIONS=6


def sketch(z):
    # Leading spatial moments of signed, newly acquired last changes.
    idx=np.arange(75)
    now=idx[(idx>=P)&(z[:,2]==0)]
    prev=[int(idx[(z[:,2]==-1)&(z[:,:2]==z[i,:2]).all(1)][0])for i in now]
    assert min(prev)>=P and len(now)>=16
    xy=z[now,:2]+.5
    axes=np.linalg.qr(xy)[0].T
    out=axes@(np.eye(75)[now]-np.eye(75)[prev])/np.sqrt(2)
    assert np.all(out[:,:P]==0.) and np.allclose(out@out.T,np.eye(D))
    return out


def geometry(z):
    k=kernels(np.concatenate([z,TARGET]))
    # Include measurement noise on the actual 48 purchase entries.
    k[:,P:75,P:75]+=np.eye(75-P)*NUGGET
    read=np.pad(READ,((0,0),(75,0)))
    q=np.pad(sketch(z),((0,0),(0,len(TARGET))))
    joint=np.vstack([read,q])
    b,_=weights(k,joint,np.arange(P))
    residual=np.broadcast_to(joint,(COUNT,*joint.shape)).copy()
    residual[:,:,:P]-=b
    k[:,:P,:P]+=np.eye(P)*NUGGET
    cond=residual@k@residual.transpose(0,2,1)
    assert np.linalg.eigvalsh(cond).min()>-1.e-8
    # Likelihood in the contrast coordinates, independent of the unit.
    h=np.linalg.qr((np.eye(P)-1./P)[:,:-1])[0]
    cov=h.T@k[:,:P,:P]@h
    log=np.linalg.slogdet(cov)[1]
    precision=h@np.linalg.inv(cov)@h.T
    return b,cond,precision,log


@lru_cache(None)
def choose(g,edge):
    z=design(g).copy()
    if edge is not None:z[...,1]=z[...,1].clip(-edge,edge-1)
    b,c,p,l=map(np.stack,zip(*(geometry(t)for t in z)))
    assert all(np.allclose(a,a[:1])for a in (p,l,b[:,:,:16],c[:,:,:16,:16]))
    v=c[:,:,:16,:16].trace(axis1=-1,axis2=-2)/16.
    cv=_catalog(g,edge)[1]
    assert np.allclose(v,cv[:,:,4]*_catalog(g,edge)[2],atol=2.e-7)
    out=dict(y=b[0,:,:16],h=b[:,:,16:],xy=c[:,:,:16,16:],xx=c[:,:,16:,16:],
             var=v[0],precision=p[0],logdet=l[0],full=cv[:,:,3]/cv[:,:,4].clip(min=1.e-10))
    return {k:np.ascontiguousarray(a,dtype="f") for k,a in out.items()}


def partition(v,x,y):
    """Conditional variance explained by the best affine predictor.

    x is [batch,6,2,2], y is [batch,6,16,2]. v is [batch,1].
    """
    a,b=x[...,0,0],x[...,1,1]
    c=(x[...,0,1]+x[...,1,0])*.5
    u,w=y.unbind(-1)
    num=(u.square().mean(-1)*b+w.square().mean(-1)*a-2.*(u*w).mean(-1)*c)
    return (num/(a*b-c*c).clamp_min(1.e-18)/v.clamp_min(1.e-15)).clamp(0.,1.)


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        parts=[choose(g,None)for g in GAPS]
        for k in parts[0]:
            self.register_buffer(k,torch.from_numpy(np.stack([p[k]for p in parts])),persistent=False)

    def geometry(self,g,edge):
        for k,q in choose(g,edge).items():
            dst=getattr(self,k)[GAPS.index(g)]
            dst.copy_(torch.as_tensor(q,device=dst.device))

    def forward(self,x,fixed=False,same=False):
        """Posterior predictive moments with Student-like scale profiling.

        A smoothed scale avoids singular evidence for constant pilots. The
        log likelihood is tempered. This defines an approximate mixture,
        with no assumption that the deployment system was drawn from it.
        """
        gap=x[:,P].long()
        v=x[:,:P]-x[:,:1]
        v=v-v.mean(-1,True)
        v=v/v.square().mean(-1,True).clamp_min(1.e-26).sqrt()
        n=len(x)
        def read(mat):
            z=mat.index_select(0,gap)
            return torch.bmm(z.reshape(n,-1,P),v[:,:,None]).reshape(z.shape[:-1])
        energy=(read(self.precision)*v[:,None]).sum(2).clamp_min(0.)
        scale=(energy+1.)/P
        lp=-.22*(self.logdet.index_select(0,gap)+(P-1)*scale.log())
        if fixed:lp=0.*lp
        w=lp.softmax(1)
        y=read(self.y)
        h=read(self.h)
        mass=w*scale
        mu=(w[:,:,None]*y).sum(1,True)
        center=y-mu
        avg=(h*w[:,None,:,None]).sum(2,True)
        diff=h-avg
        def expectation(t):
            z=t.index_select(0,gap)
            return torch.bmm(mass[:,None],z.transpose(1,2).reshape(n,COUNT,-1)).reshape(n,N,*t.shape[3:])
        base=expectation(self.xx)
        link=expectation(self.xy)
        within=(self.var.index_select(0,gap)*mass).sum(1,True)
        between=(w*center.square().mean(-1)).sum(1,True)
        cross=torch.einsum("nki,nakj->naij",center*w[:,:,None],diff)
        more=(diff.transpose(2,3)*w[:,None,None])@diff
        risk=within+between
        direct=partition(within,base,link)
        extent=partition(risk,base+more,link+cross)
        pure=partition(risk,base+more,cross)
        if same:
            extent=direct
            pure=0.*pure
            more=0.*more
            between=0.*between
            risk=within
        var=self.var.index_select(0,gap)
        full=((1.-self.full.index_select(0,gap))*(mass*var)[:,None,:]).sum(2)/within.clamp_min(1.e-15)
        snr=(more.diagonal(dim1=-2,dim2=-1).sum(-1)/(base.diagonal(dim1=-2,dim2=-1).sum(-1)+1.e-12))
        expanded=lambda z:z.expand_as(extent)
        return torch.stack((extent,direct,full,pure,extent-direct,snr.log1p(),
              expanded(w.square().sum(1,True)),expanded(between/risk.clamp_min(1.e-15)),
              expanded(risk.log1p()),expanded(mu.square().mean(-1).log1p())),2)
