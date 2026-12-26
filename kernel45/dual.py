"""Conditional actions with analytically transported responses.

Each model in the library is an exterior precision operator and a
linear map to the hidden increment. Its weight depends on the *same*
trace as the neural reader, through exterior angular evidence, causal
predictability and the directions of conditional responses. The head
learns the utility of these actions in the training measure.
"""
import numpy as np
import torch
from torch import nn
from alias44 import operator_bank as B,dispersion as D,transport as T
from design43 import continuum as U,aperture as A,designs as F


def laws(xyz,which):
    # Shared wavelength hypotheses, diffuse wave spectra with different
    # scales, mean advection and decorrelation.
    wave,tags=D.dictionary(xyz)
    keep=(tags[:,0]==1)&(tags[:,3]==1.)
    spread=(tags[:,0]!=1)
    drift,dt=T.dictionary(xyz)
    j=np.arange(len(dt))
    moving=(dt[:,0]==1)&(j%37%2==0)
    blocks=[wave[keep],wave[spread],drift[moving]]
    meta=np.vstack([tags[keep],tags[spread],dt[moving]])
    meta[-moving.sum():,0]=3
    return np.concatenate(blocks),meta


def filters(xyz):
    q,m,h,g=B.C.factors(xyz,noise=(.008,.105),builder=laws,variance=True)
    a,b=np.triu_indices(74)
    # Accumulate quadratic forms after per-model re-scaling.
    tri=(g[:,a,b]*(1.+(a!=b))).T
    sign=m[:,0]
    classes=np.array([(sign==j).astype(float)for j in (0,1,2,3)]).T
    assert (classes.sum(0)>0).all()
    duration=m[:,2].copy()
    duration[sign==3]=np.hypot(duration[sign==3],m[sign==3,3])
    bands=np.stack([m[:,1],duration,m[:,4],m[:,6],m[:,7]],1)
    # For each layout, all predictors index identical hypotheses.
    return q,a,b,tri,h.transpose(2,0,1).reshape(74,-1),m[:,5],classes,bands


class Image(nn.Module):
    def __init__(self):
        super().__init__()
        with B.limited():
            cols=list(zip(*(filters(x) for x in B.geometry())))
        for j,(k,c) in enumerate(zip(("q","a","b","p","h","det","labels","bands"),cols)):
            v=np.stack(c)
            if j in (0,1,2,6):
                assert all(np.array_equal(x,c[0])for x in c)
                v=v[0]
            self.register_buffer(k,torch.as_tensor(np.ascontiguousarray(v),
                       dtype=torch.long if j in (1,2) else torch.float32),persistent=False)

    def forward(self,x,j):
        value=x-x[:,:1]
        level=A.rms(value-value.mean(1,True))
        b=(value/level)@self.q
        prod=b.index_select(1,self.a)*b.index_select(1,self.b)
        # Evaluating all four operators on a single observed vector
        # avoids data-dependent gathers of huge matrices in a CUDA graph.
        # Only the true layout is relevant. The other three results vanish.
        row=torch.arange(len(x),device=x.device)
        power=(prod@self.p)[j,row].clamp_min(.001)
        v=(b@self.h)[j,row].reshape(len(x),-1,16)
        bands=self.bands.index_select(0,j)
        z=-.5*(power.log()*74.+self.det.index_select(0,j))
        mass=z[:,:,None].masked_fill(self.labels[None]<.5,-10000.)
        weights=(mass/2.).softmax(1)
        gain=(mass/2.).logsumexp(1)-self.labels.sum(0).log()
        pdf=(gain-gain.amax(1,True)).clamp(min=-30.)
        pred=weights.transpose(1,2).bmm(v)
        noise=power*bands[:,:,3]/(72.*16.)
        risk=noise+v.square().mean(-1)
        train=weights.transpose(1,2).bmm(torch.cat([bands[:,:,:3],risk[:,:,None]],2))
        var=(train[:,:,3]-pred.square().mean(-1)).clamp_min(0.)
        props=torch.cat([train[:,:,:3],var[:,:,None].sqrt()],2)
        return pred*level[:,None],torch.cat([pdf*.15,props.flatten(1).log1p()],1)


class Reader(U.Reader):
    def __init__(self,bank,key="Dual"):
        super().__init__(bank,"NoLong")
        self.kind=key
        self.image=Image()
        self.learn=.84
        self.mixer=nn.Sequential(nn.Linear(288+20+25+8,160),nn.SiLU(),nn.Linear(160,80),
                                 nn.SiLU(),nn.Linear(80,5))
        self.risk=nn.Sequential(nn.Linear(288+20+25+8,112),nn.SiLU(),nn.Linear(112,2))
        self.register_buffer("bias",torch.tensor([-1.,-1.,-1.,-1.,2.]))
        self.register_buffer("flip",torch.tensor([1.,-1.,1.,1.,1.]))
        self.rule="Learned"

    def estimate(self,x,raw,j):
        data,extra=self.sensor.complete(x,raw,j)
        y,views,h=self.channel(data,extra,F.frames(j))
        u=torch.cat([x,raw],1)
        cand,desc=self.image(u,j)
        rates=torch.cat([cand,y[:,None].detach()],1)
        if self.kind=="DualReverse":rates=rates*self.flip[None,:,None]
        if self.kind=="DualEmpty":rates=torch.cat([rates[:,:4]*0.,rates[:,4:]],1)
        a=u-u[:,:1]
        q=a-a.mean(1,True)
        norm=A.rms(q)
        z=q/norm
        # Increment rates at repeated observations, late energy,
        # spatial kurtosis and pairwise compatibility of candidate fields.
        diff=x[:,3:19]-x[:,19:35]
        time=A.rms(diff)+.01*norm
        extras=torch.cat([A.rms(z[:,:19]),A.rms(z[:,19:35]),A.rms(z[:,35:55]),
                          A.rms(z[:,55:]),(time/norm).log(),z.abs().amax(1,True),
                          z.pow(4).mean(1,True).log1p(),A.rms(y.detach())/time],1)
        l=rates/time[:,None]
        m=(l@l.transpose(1,2)/16.).flatten(1).asinh()
        inp=torch.cat([h.detach(),desc,m,extras.clamp(-6.,10.)],1)
        if self.kind=="DualBlind":inp=torch.cat([h.detach(),inp[:,288:]*0.],1)
        w=(self.mixer(inp)+self.bias).softmax(1)
        if self.rule=="Only":w=torch.cat([w[:,:4]*0.,w[:,4:]*0.+1.],1)
        if self.rule=="Invert":w=w*self.flip
        a=(w[:,:,None]*rates).sum(1)
        # Straight-through unit derivative keeps the direct predictor
        # trainable when the statistical expert initially dominates.
        if self.training and self.kind!="DualExact":
            a=a+(y-y.detach())
        else:
            a=a+w[:,4:]*(y-y.detach())
        return a,views,self.risk(inp)
