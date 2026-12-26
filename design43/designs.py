"""Two decisions, two four-site stencils each. Shared signed coordinates.

First choose the time aperture (revisit sites measured at t=-1) or spatial normal.
Then observe the first four reports before choosing between the
other missing time stencil and the tangential extension.
"""
import numpy as np
import torch
from torch import nn
from . import arrangement as R,aperture as A,prolong as P,transport as T


def table():
    m=R.layouts()
    a,b=m[0].reshape(2,4)
    c,d=m[9].reshape(2,4)
    plan=np.array([np.r_[a,b],np.r_[a,d],np.r_[c,b],np.r_[c,d]])
    assert np.unique(plan).size==16
    assert all(set(v)==set(m[j])for v,j in zip(plan,(0,16,19,9)))
    return plan


def extend():
    # Map each spatial contrast from its exterior face into the four
    # reflected views. A missing sensor is never referenced. All four
    # reference locations belong to the original 67, at t=0.
    _,p,c,_=A.layout()
    pos=c[table()[3],:2]
    ref=pos.copy()
    ref[:4,0]=np.where(ref[:4,0]<10,4,15)
    ref[4:,1]=np.where(ref[4:,1]<10,9,10)
    idx={tuple(v):i for i,v in enumerate(p)}
    index=np.array([idx[i,j,0]for i,j in ref])
    assert set(index)==set(range(4,8))
    view=[]
    for h,v in ((0,0),(1,0),(0,1),(1,1)):
        mask=np.array([h,v])
        target=np.where(mask,19-pos,pos)
        loc={tuple(t):j for j,t in enumerate(pos)}
        perm=np.array([loc[tuple(q)]for q in target])
        assert np.array_equal(np.where(mask,19-ref,ref),ref[perm])
        view.append(perm)
    return index,np.array(view)


def assembly():
    restore=[]
    for p in table():
        v=np.eye(8)[np.minimum(p,7)]*(p<8)[:,None]
        restore.append(v)
    return np.array(restore,dtype=np.float32)


class Sensor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=A.Encode()
        ref,view=extend()
        long=lambda t:torch.as_tensor(t,dtype=torch.long)
        self.register_buffer("lag",P.extrapolate())
        self.register_buffer("plan",long(table()))
        self.register_buffer("ref",long(ref))
        self.register_buffer("view",long(view))
        self.register_buffer("stencil",torch.tensor(assembly()))
        self.register_buffer("arms",long(np.arange(4)))
        self.register_buffer("space",torch.tensor(table()>=8))

    def complete(self,x,raw,j,kind="Predict"):
        # Hard insertion. Never estimate a report that was measured.
        known=P.fill(x,self.lag,kind)
        mix=self.stencil[j]
        insert=raw[:,None].bmm(mix).squeeze(1)
        exact=torch.where(mix.sum(1)>0,insert,known)
        z=torch.cat([x,exact],1).index_select(1,self.enc.back)
        v=(raw-x.index_select(1,self.ref))*self.space[j]
        return z,v.index_select(1,self.view.flatten()).unflatten(1,(4,8))

    def reports(self,x):
        # For source training only. All alternatives exist by design.
        return x.index_select(1,self.plan.flatten()+67).unflatten(1,(4,8))


def ask4(ask,idx):
    return torch.cat([ask(j)for j in idx.unbind(1)],1)


def access(model,x,ask,mode="Learned",forced=None):
    # This interface has only the prefix and a scalar query function.
    score=model.decide(x)
    if forced is not None:
        a=forced//2
    else:
        a=score[:,0].gt(0.).long()
        if mode=="Static":a=score[:,1:].argmin(1)//2
        if mode=="Cap":a=score[:,1:4].argmin(1)//2
    first=ask4(ask,model.sensor.plan[2*a,:4])
    delta=model.second(x,a,first)
    if forced is not None:b=forced%2
    elif mode=="Static":b=score[:,1:].argmin(1)%2
    elif mode=="Open":b=score[:,1:].gather(1,2*a[:,None]+model.sensor.arms[None,:2]).argmin(1)
    else:b=delta.flatten().lt(0.).long()
    if mode=="Cap":b=b*(1-a)
    j=2*a+b
    last=ask4(ask,model.sensor.plan[j,4:])
    r=torch.cat([first,last],1)
    return j,r,score,delta


def frames(j):
    return torch.stack([j//2,j%2],1)


def ratios(x,amp,scale):
    # Three units distinguish a slowly varying wall gradient from
    # a large shear, without knowing which regime produced it.
    level=x/scale[:,None]
    rate=x/(amp+.008*scale)[:,None]
    norm=x/(A.rms(x)+.004*scale[:,None])
    return torch.cat([level,norm,.4*rate.clamp(-6.,6.)],-1)


def end_error(p,y,unit):
    # Identical to the physical term in reference.Fixed.
    den=.65*unit+.35*(.12*unit.square()+y.square().mean(-1,keepdim=True)).sqrt()
    return (p.sub(y).square().mean(-1,keepdim=True)+(.004*unit).square()).sqrt()/den
