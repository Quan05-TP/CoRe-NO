"""Contrast likelihood for partially observed cuts. Only visible readings enter.

For each six-station edge, integrate out a constant and one variance per
usable time channel under four radial length scales. A single posterior
over length is shared within a cut. The level and difference channels need
not be independent, so the mixing scores are tempered composite likelihoods.
Interpolation defines features. It never creates a new observation.
"""
from functools import lru_cache
import numpy as np
import torch
from .frames import Public,geometry
from .operator import Reach
from .pilot import build

MODES=("Stencil","SameLength","InverseDistance","FlatWeights","TrendLength","LevelLength")
LENGTHS=(.7,1.75,4.5,12.)


@lru_cache(maxsize=1)
def tables():
    xy=geometry()["xy"][:,:24].reshape(-1,6,2).astype("d")
    d2=((xy[:,:,None]-xy[:,None])**2).sum(-1)
    mesh,groups=np.unique(d2,axis=0,return_inverse=True)
    groups=groups.reshape(-1,4)
    h=len(mesh)
    l=np.array(LENGTHS)
    g=np.exp(-.5*mesh[:,None]/l[None,:,None,None]**2)
    # The small nugget also regularizes degenerate or padded positions.
    cov=g+.018*np.eye(6)
    krig=np.zeros((h,64,len(l),6,6))
    contrast=np.zeros_like(krig)
    volume=np.zeros((h,64,len(l)))
    inv=np.zeros((h,64,6,6))
    for bits in range(1,64):
        ix=np.where((bits>>np.arange(6))&1)[0]
        n=len(ix)
        c=cov[:,:,ix][:,:,:,ix]
        k=np.linalg.inv(c)
        a=k.sum(-1,keepdims=True)
        den=a.sum(-2,keepdims=True)
        w=a/den
        q=k-a@w.swapaxes(-2,-1)
        # Right multiplication by a row of observations. Prediction is
        # the GLS mean plus the conditional residual. Visible rows go
        # through an exact identity by construction.
        coeff=q@cov[:,:,ix]+w
        krig[:,bits][:,:,ix,:]=coeff
        u,v=np.ix_(ix,ix)
        contrast[:,bits][:,:,u,v]=q
        _,ld=np.linalg.slogdet(c)
        volume[:,bits]=ld+np.log(den[...,0,0]/n)
        near=1./(.0125+mesh[:,ix])
        inv[:,bits][:,ix,:]=near/near.sum(1,keepdims=True)
    def cast(x):
        return torch.from_numpy(x.reshape(-1,*x.shape[2:]).astype("f"))
    return dict(group=torch.as_tensor(groups.copy()),powers=1<<torch.arange(6),
                krig=cast(krig),quadratic=cast(contrast),volume=cast(volume),inv=cast(inv))


class Partial(Public):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        for name,x in tables().items():self.register_buffer(name,x,persistent=False)

    def complete(self,z,m,code):
        # The same sites must be present through all observed times.
        n=len(z)
        keep=m[:,-1,:24].reshape(-1,6)
        key=self.group.index_select(0,code).flatten()*64+(keep.long()*self.powers).sum(-1)
        local=z[:,:,:24].reshape(n,9,4,6).transpose(1,2).reshape(-1,9,6)
        if self.mode=="InverseDistance":
            add=local.bmm(self.inv.index_select(0,key))
        else:
            k=self.krig.index_select(0,key)
            if self.mode=="FlatWeights":
                blend=k.mean(1)
            elif self.mode=="SameLength":
                blend=k[:,2]
            else:
                # Project out the unknown level before measuring roughness.
                count=keep.sum(-1,True)
                r=local-local.sum(-1,True)/count.clamp_min(1.)[:,None]*keep[:,None]
                energy=r.square().sum(-1,True)
                v=r/(energy+1.e-8).sqrt()
                q=self.quadratic.index_select(0,key)
                err=((v[:,None]@q)*v[:,None]).sum(-1)
                ld=self.volume.index_select(0,key)
                evidence=ld[:,:,None]+(count[:,None]-1.)*err.clamp_min(1.e-6).log()
                usable=energy.transpose(1,2)/(1.e-6+energy.transpose(1,2))
                if self.mode=="TrendLength":usable=usable[:,:,5:];evidence=evidence[:,:,5:]
                if self.mode=="LevelLength":usable=usable[:,:,:5];evidence=evidence[:,:,:5]
                score=(evidence*usable).sum(-1)/usable.sum(-1).clamp_min(1.)
                weight=(-.5*score*(count>=3)).softmax(-1)
                blend=(k*weight[:,:,None,None]).sum(1)
            add=local.bmm(blend)
        a=torch.where(keep[:,None].bool(),local,add)
        fill=a.reshape(n,4,9,6).transpose(1,2).flatten(2)
        return torch.cat((fill,z[:,:,24:]),2)

    def forward(self,packet,valid=None,last=False):
        z,m,code,timing,scale=super().forward(packet,valid,last)
        return self.complete(z,m,code),m,code,timing,scale


def model(kind):
    if kind not in MODES:return build(kind)
    core=Reach("NoProduct")
    core.public=Partial(kind)
    return core
