"""A conditional distribution over changes in the unobserved region.

The decoder produces a common background plus transported disturbances.
Fit the conditional law of the terminal field under the energy score.
The shape of this law can change without moving the point estimate.
Equivariance averages are taken in physical coordinates. No sorting or
normalization mixes predictions from different examples.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import channels as C, intake as I, orbit as O
from inverse29.response import maps
from inverse29 import physics as K
from transport28 import affine as F


def tables(mode):
    ix,restore,avg=maps(mode)
    which=np.arange(160).reshape(4,4,10)
    take=np.zeros(160,dtype=np.int64)
    take[I.CORE]=np.arange(16)
    core=take[restore[:,I.CORE]]
    assert all(np.array_equal(np.sort(z),np.arange(16))for z in core)
    return dict(index=ix,undo=restore,inner=core,core=I.CORE,
                mask=(ix!=75).astype("f4"),station=avg.astype("f4"),
                edge=K.graph(mode)[1].T.astype("f4"),
                flip=np.asarray([0.,0.,1.,1.],dtype="f4")[None,:,None])


@torch.no_grad()
def whiten(mode,data):
    if data is None:
        return torch.zeros(84,84),torch.zeros(84,84)
    idx=torch.as_tensor(tables(mode)["index"],device=data[0].device)
    moment=torch.zeros(2,84,84,dtype=torch.double,device=idx.device)
    n=0
    for z in data:
        for raw in z[:98304].split(4096):
            x=raw[:,0,:75].double()
            f,p,rate,s=O.centered(x)
            for i,d in enumerate((f/s,F.canonical(x)[0])):
                t=O.project(d,idx).reshape(-1,84)
                moment[i]+=t.T@t
            n+=len(x)*4
    l,b=torch.linalg.eigh(moment/n)
    return ((b*(l.clamp_min(0.)+.003).rsqrt()[:,None,:])@b.transpose(1,2)).float().unbind()


def root(x,eps=1.e-8):
    return (x.square().mean(-1,keepdim=True)+eps).sqrt()


class Law(nn.Module):
    """Eight equally weighted candidate changes. One conditioning row."""
    def __init__(self,mode,style,data=None):
        super().__init__()
        self.mode=mode
        self.style=style
        self.light=style=="Light"
        self.physical=style not in ("Affine","Invariant")
        self.share=style!="OneView"
        self.point=style in ("Point","PointPair","PointPure")
        self.direct=style in ("Dense","Point","PointPair","Atoms","Affine")
        self.pair=style in ("PointPair","Joint")
        self.k=4 if self.light else 8
        self.width=w=384 if self.light or style=="Small" else 512
        self.gain=1. if style!="Low" else .5
        white,relative=whiten(mode,data)
        self.register_buffer("white",white)
        self.register_buffer("relative",relative)
        for k,r in tables(mode).items():
            self.register_buffer(k,torch.tensor(r))
        self.read=nn.Sequential(nn.Linear(256,w),*(C.Unit(w) for j in range(4)),nn.LayerNorm(w))
        self.context=nn.Sequential(nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,160))
        self.probe=nn.Sequential(nn.Linear(w+48,224),nn.SiLU(),nn.Linear(224,6))
        if not self.direct:
            self.left=nn.Linear(168,w,bias=False)
            self.mix=nn.Linear(w,2*w)
            self.restore=nn.Linear(w,160,bias=False)
            self.coupled=style!="NoExchange"
        if not self.point:
            self.head=nn.Linear(w,256)
            self.spread=nn.Linear(256,self.k*16)
            self.register_buffer("pairs",torch.triu_indices(self.k,self.k,1))

    def coordinates(self,x):
        f,p,local,s=O.centered(x)
        relative,size=F.canonical(x)
        step=x@self.edge
        rate=root(step,1.e-20)
        if self.physical:
            z=O.project(f/s,self.index)
            sign=1.-2.*self.flip*p[:,None]
            z=z*sign
            scale=(.11*s.square()+local.square()+.000004).sqrt()
            meta=torch.cat((p,(s*20.).log(),(local/s).log(),(40.*scale).log()),1)
            shape=z@self.white
        else:
            z=O.project(relative,self.index)
            sign=1.+0.*self.flip
            sign=sign.expand(len(x),-1,-1)
            speed=rate/size.clamp_min(1.e-10)
            scale=(.18*size.square()+rate.square()).sqrt()
            diff=root(relative[:,:8]-relative[:,8:16])
            meta=torch.cat([speed,(speed+.0001).log(),diff,(diff+.0001).log()],1)
            shape=z@self.relative
        inp=torch.cat([z,shape,self.mask.expand(len(x),-1,-1),meta[:,None].expand(-1,4,-1)],2)
        if not self.share:
            inp=inp[:,:1].expand(-1,4,-1)
        return inp,sign,scale*40.,rate*40.

    def paths(self,h,z,scale,rate):
        # The centered temporal signal and its whitened spatial companion
        # can move at different rates. Cross-scale exchange depends only
        # on the measured record. Increments can be arbitrarily small.
        signal=z[:,:,:84]
        whitened=z[:,:,84:168]
        trend=signal-signal@self.station
        a=trend/root(trend,1.e-4)
        if self.style=="NoHistory":a=0.*a
        if self.style=="NoShape":whitened=0.*whitened
        forcing=self.left(torch.cat((whitened,a),2))
        gain,rot=self.mix(h).chunk(2,2)
        g=torch.tanh(gain)*forcing
        if self.coupled:
            u,v=g.chunk(2,2)
            # Cayley map transfers energy between paired coordinates.
            r,t=rot.chunk(2,2)
            theta=(r+.35*t).tanh()
            e=1./(1.+theta.square())
            s,c=2.*theta*e,2.*e-1.
            g=torch.cat((c*u-s*v,s*u+c*v),2)
        if self.style=="Static":g=forcing
        return self.restore(g)

    def decode(self,x):
        z,sign,scale,rate=self.coordinates(x)
        h=self.read(z)
        value=self.context(h)
        if not self.direct:
            value=value+.24*self.paths(h,z,scale,rate)
        if self.share:
            value=value.gather(2,self.undo[None].expand(len(x),-1,-1))
            value=value*sign
        views=value*scale[:,None]
        mean=views.mean(1)
        t=mean.index_select(1,self.core)
        y=views.detach().index_select(2,self.core)
        v=t.detach()
        features=torch.cat((h.detach().mean(1),v,v.abs(),(y-v[:,None]).square().mean(1)),1)
        prob=self.probe(features)
        if self.point:
            shifts=y
        else:
            mid=h if self.style!="Isolate" else h.detach()
            r=self.spread(nn.functional.silu(self.head(mid))).reshape(len(x),4,self.k,16)
            if self.share:
                r=r.gather(3,self.inner[None,:,None].expand(len(x),-1,self.k,-1))*sign[:,:,None]
            delta=r.mean(1)*scale[:,None]
            if self.style=="Balanced":delta=delta-delta.mean(1,keepdim=True)
            if self.style=="SymmetricLaw":
                delta=torch.cat([delta[:,:self.k//2],-delta[:,:self.k//2]],1)
            ref=t.detach() if self.style in ("Isolate","Residual") else t
            shifts=ref[:,None]+delta
        return mean,prob,views,shifts,scale,rate

    def forward(self,x):
        m,p,v,z,s,d=self.decode(x)
        if not self.training:
            return m,p
        return m,torch.cat((p,v.flatten(1),z.flatten(1),s,d),1)

def energy(z,y,pairs):
    # Population energy score for the actual K-point measure. Include
    # its zero diagonal with denominator K^2. Do not use a fair-ensemble
    # estimator, whose optimization for fixed particles is different.
    a=root(z-y[:,None],2.e-6).mean(1)
    diff=z.index_select(1,pairs[0])-z.index_select(1,pairs[1])
    b=root(diff,2.e-6).sum(1)/(z.shape[1]**2)
    return a-b


def loss(p,y,q,net):
    name=net.style
    t=y.index_select(1,net.core)
    v=p.index_select(1,net.core)
    views=q[:,6:646].reshape(-1,4,160)
    # The marginal target is mean spatial RMSE, not squared error.
    # Heavy interventions must not determine gradients on small signals.
    scale=q[:,-2:-1].detach()
    s=(scale+.35).sqrt()
    weight=(1.16/s).clamp(.5,2.0)
    if name=="Plain":weight=1.
    m=(weight*root(v-t,.00012)).mean()
    strip=(weight*root(p-y,.001)).mean()
    aux=(root(views-y[:,None],.001)).mean()
    truth=C.score_terms(v.detach(),t)
    prob=nn.functional.binary_cross_entropy_with_logits(q[:,:5],truth[:,:5])
    spread=nn.functional.smooth_l1_loss(q[:,5],truth[:,5])
    obj=m+.31*strip+.105*aux+.11*prob+.018*spread
    if name=="Squared":
        obj+=.14*(p-y).square().mean()
    if net.pair:
        obj+=.25*(O.loss(p,y,q[:,:646],net)-C.objective(p,y,q,net,pair=False))
    if not net.point:
        z=q[:,646:-2].reshape(-1,net.k,16)
        law=energy(z,t,net.pairs)
        if name=="OnlyLaw":
            obj=obj-.92*m
        if name=="Independent":
            law=root(z-t[:,None],2.e-6).mean(1)
        obj+=.61*net.gain*(weight*law).mean()
    return obj


def build(mode,key,data=None):
    net=Law(mode,key,data)
    net.scheme="Regular"
    return net,loss
