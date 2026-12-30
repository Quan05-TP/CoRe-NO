"""A bank of exterior transfer tests for signed change fields.

No fit to a target field. Every matrix in this module depends only on
public coordinates. A test holds out a whole side (including all times
at those sites) and predicts two *recent changes* on it. The same prior
then predicts the spatial contrast at the hole. A variance reduction for
a proposed design is computed without knowing any of its readings.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from reach53.aperture import GAPS, CORE, design

# The longitudinal length is shorter than the transverse length. The
# velocity has both signs. Rotations by pi duplicate the opposite sign.
AXES=np.pi*np.arange(8)/8
SCALES=(3.,9.,24.)
RATES=(-3.,0.,3.)
FAMILY=[(a,b,s)for a in AXES for b in SCALES for s in RATES]
FAMILY+= [(None,b,0.)for b in SCALES]
COUNT=len(FAMILY)
NUGGET=.0025
TARGET=np.array([(x,y,t)for t in (-1,0)for x,y in CORE])
CONTRAST=np.eye(16)-1./16
READ=np.hstack([-CONTRAST,CONTRAST])
FEATURES=6


def kernels(pos):
    """Positive semidefinite by pullback from a stationary Gaussian."""
    k=[]
    d=pos[:,None].astype("d")-pos[None].astype("d")
    x,y,t=d.transpose(2,0,1)
    for a,length,velocity in FAMILY:
        if a is None:
            r2=(x*x+y*y)/length**2
        else:
            u,v=np.cos(a),np.sin(a)
            r2=((x*u+y*v-velocity*t)/length)**2+((x*v-y*u)/(3.*length))**2
        # Avoid a degenerate prior on an exactly stationary field.
        k.append(np.exp(-.5*(r2+.16*t*t)))
    return np.stack(k)


def weights(k,read,index):
    """Ordinary kriging with a common unknown offset.

    read has rows summing to zero. Return maps from subset 'index' to
    each requested contrast, and the mean diagonal of the residual law.
    """
    cross=read@k[:,:,index]
    gram=k[:,index][:,:,index]+NUGGET*np.eye(len(index))
    z=np.linalg.inv(gram)
    m=z.sum(1)
    full=cross@z
    w=full-full.sum(-1,keepdims=True)*(m/m.sum(1,keepdims=True))[:,None]
    error=(read@k*read[None]).sum(-1)-(w*cross).sum(-1)
    assert np.abs(w.sum(-1)).max()<1.e-8 and error.min()>-1.e-8
    return w,error.mean(1).clip(min=0)


def face(z):
    xy=z[:,:2]+.5
    axis=np.abs(xy).argmax(1)
    return axis*2+(xy[np.arange(len(xy)),axis]>0).astype(int)


def challenges(z):
    """Two newest differences on each side, selected from the pilot."""
    idx=np.arange(75)
    labels=face(z)
    rows=[]
    for s in range(4):
        now=idx[(labels==s)&(idx>=18)&(idx<26)]
        assert len(now)==2 and np.array_equal(z[now]-z[now-9],[[0,0,1]]*2)
        test=np.eye(75)[now]-np.eye(75)[now-9]
        train=idx[labels!=s]
        assert not np.any(test[:,train])
        rows.append((train,test))
    return rows


def sheet(z):
    assert z.shape==(75,3)
    k=kernels(np.vstack((z,TARGET)))
    read=np.pad(READ,((0,0),(75,0)))
    w,r=weights(k,read,np.arange(75))
    _,start=weights(k,read,np.arange(27))
    prior=(read@k*read[None]).sum(2).mean(1)
    assert (r<=start+1.e-8).all() and (start<=prior+1.e-8).all()
    rem=[]
    err=[]
    for train,b in challenges(z):
        out,v=weights(k[:,:75,:75],b,train)
        # Store the difference of the prediction and the held-out signal.
        d=np.broadcast_to(-b,(COUNT,*b.shape)).copy()
        d[:,:,train]=out
        rem.append(d)
        err.append(v)
    d=np.concatenate(rem,axis=1)
    pars=np.array([[length/24,abs(speed)/3,float(a is None)] for a,length,speed in FAMILY])
    # Invariant to reflection and a simultaneous rotation of all axes.
    meta=np.column_stack([pars,r/prior,start/prior,np.mean(err,axis=0)])
    assert meta.shape==(COUNT,FEATURES)
    return np.concatenate([w,d],axis=1),meta,prior


@lru_cache(None)
def _catalog(g,edge):
    specs=design(g).copy()
    if edge is not None:specs[...,1]=specs[...,1].clip(-edge,edge-1)
    data=[sheet(z)for z in specs]
    mats,meta,prior=map(np.stack,zip(*data))
    assert np.abs(mats.sum(-1)).max()<1.e-8
    assert np.allclose(meta[:,:,4],meta[:1,:,4]) and np.allclose(prior,prior[:1])
    return tuple(np.ascontiguousarray(v,dtype="f")for v in (mats,meta,prior))


def tables(edge=None):
    return tuple(torch.from_numpy(np.concatenate(s))for s in zip(*[_catalog(g,edge)for g in GAPS]))


class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        for k,v in zip(("mat","features","prior"),tables()):
            self.register_buffer(k,v,persistent=False)

    def adapt(self,g,edge):
        # Replace only the relevant set of six. The geometry is public
        # even for a purchase which will not be made.
        a=6*GAPS.index(g)
        parts=_catalog(g,edge)
        for name,v in zip(("mat","features","prior"),parts):
            dst=getattr(self,name)[a:a+6]
            dst.copy_(torch.as_tensor(v,device=dst.device))

    def forward(self,v,code):
        mat=self.mat.view(len(GAPS)*6,-1,75).index_select(0,code)
        fit=torch.bmm(mat,v.unsqueeze(-1)).reshape(-1,COUNT,24)
        return fit[:,:,:16],fit[:,:,16:].reshape(-1,COUNT,4,2),self.features.index_select(0,code)
