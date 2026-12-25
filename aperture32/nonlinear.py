"""Recover conditional internal modes from a single 75-entry history.

One model fits all three source families. Four equivalent coordinate
frames are evaluated through shared weights. Canonical slots contain
only values from the acquired array. All missing slots are masked.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import channels as C
from . import data as D, tracks as T


def geometry(layout,pad=224):
    a=D.GRID[layout]
    order=sorted(set(tuple(T.reflect(row,h))for row in a for h in range(4)))
    assert len(order)<=pad
    index=[]
    undo=[]
    for h in range(4):
        g=T.find(np.stack([T.reflect(v,h)for v in a]))
        v=[g.get(r,75)for r in order]
        assert len(set(v)-{75})==75
        index.append(v+[75]*(pad-len(v)))
        dst=np.arange(160).reshape(4,4,10)
        if h&1:dst=dst[:,::-1]
        if h&2:dst=dst[:,:,::-1]
        undo.append(dst.ravel())
    # Difference with the nearest earlier acquired sample. If there
    # is none, difference with the next acquired sample. Zeros for
    # singletons. Work directly on input values for small changes.
    ix=[]
    lag=[]
    for j,row in enumerate(a):
        options=np.flatnonzero(np.all(a[:,:2]==row[:2],1))
        t=row[2]-a[options,2]
        delta=np.where(t>0,t,np.where(t<0,-t+6,32))
        opt=options[np.argmin(delta)]
        ix.append(opt)
        lag.append(row[2]-a[opt,2])
    return dict(index=torch.tensor(np.array(index),dtype=torch.long),
                before=torch.tensor(ix,dtype=torch.long),dt=torch.tensor(lag).float(),
                undo=torch.tensor(np.array(undo),dtype=torch.long),core=torch.tensor(D.I.CORE,dtype=torch.long),
                flip=torch.tensor([0.,0.,1.,1.])[None,:,None])


def rms(v,keep=True,eps=1.e-16):
    return v.square().mean(-1,keepdim=keep).clamp_min(eps).sqrt()


class Reader(nn.Module):
    def __init__(self,style,data,layout,width=384):
        super().__init__()
        self.style=style
        assert style in ("Regress","Covariant","NoRate")
        for k,v in geometry(layout).items():self.register_buffer(k,v)
        self.register_buffer("slope",self.dt.sign()/self.dt.abs().clamp_min(1.))
        self.register_buffer("factor",(self.dt!=0.).float().mean().rsqrt())
        self.register_buffer("mask",(self.index!=75).float())
        self.register_buffer("white",self.whiten(data))
        self.read=nn.Sequential(nn.Linear(1120+8,width),*(C.Unit(width)for _ in range(3)),nn.LayerNorm(width))
        self.output=nn.Sequential(nn.Linear(width,2*width),nn.SiLU(),nn.Linear(2*width,160))
        self.bound=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,16))

    def signals(self,x):
        delta=(x-x.index_select(1,self.before))*self.slope
        z=x-x[:,:1]
        z=z-z.mean(1,keepdim=True)
        s=rms(z)
        t=rms(delta)*self.factor
        ratio=t/s
        # Odd temperature fluctuations under vertical reflection.
        # A weak centered thermal contrast can also be observed on
        # non-thermal fields. Covariant uses only differences.
        native=x.mean(1,keepdim=True)
        warm=torch.sigmoid((native-.26)*24.)
        if self.style =="Covariant":
            polarity=(x[:,:2]+x[:,2:4].neg()).mean(1,keepdim=True).abs()/s
            warm=(2.8*(polarity-1.1)).sigmoid()*((.55-ratio)*9.).sigmoid()
        sign=1.-2.*warm[:,None]*self.flip
        h=torch.cat((z/s,delta/t),1)
        b=torch.cat((h[:,:75],h[:,:1]*0.,h[:,75:],h[:,:1]*0.),1)
        b=b.reshape(len(x),2,76).index_select(2,self.index.flatten())
        b=b.reshape(len(x),2,4,-1).transpose(1,2).flatten(2)
        b=b*sign
        q=(x[:,:8]-x[:,8:16])/t
        extra=torch.cat((ratio,ratio.clamp_min(1.e-8).log().clamp(-7.,3.),
                  warm,ratio.sqrt(),rms(q),q.abs().mean(1,keepdim=True),
                  (z[:,:8]*z[:,8:16]).mean(1,keepdim=True)/s.square(),
                  (delta*z).mean(1,keepdim=True)/(t*s)),1)
        return b,extra.clamp(-10.,10.),sign,t

    @torch.no_grad()
    def whiten(self,data):
        m=self.index.shape[1]*2
        if data is None:return torch.zeros(m,m)
        self.to(data[0].device)
        h=torch.zeros((m,m),device=self.index.device,dtype=torch.float64)
        count=0
        for f in data:
            for v in f[:12288].split(2048):
                z=self.signals(v[:,0,:75].double())[0].reshape(-1,m)
                h.add_(z.T@z)
                count+=len(z)
        a,b=torch.linalg.eigh(h/count)
        return ((b*(a.clamp_min(0.)+.003).rsqrt())@b.T).float()

    def hidden(self,x):
        b,e,sign,t=self.signals(x)
        z=b@self.white
        a=torch.cat((b,z,self.mask.expand(len(b),-1,-1),e[:,None].expand(-1,4,-1)),2)
        return self.read(a),sign,t

    def forward(self,x):
        h,sign,t=self.hidden(x)
        gain=sign*(40.*t)[:,None]
        v=self.output(h)
        v=v.gather(2,self.undo[None].expand(len(h),-1,-1))*gain
        p=v.mean(1)
        scale=40.*t
        logits=self.bound(h.detach()).mean(1)
        return p,(v,scale,logits)


def loss(p,y,q,model):
    v,scale,logits=q
    e=(p-y)
    c=e.index_select(1,model.core)
    target=y.index_select(1,model.core)
    # Reference magnitudes enter optimization only.
    err=rms(c,eps=.0001)
    latent=rms(e,eps=.00025)
    truth=(c.detach().abs()<target.abs()).float()
    calibration=nn.functional.binary_cross_entropy_with_logits(logits,truth)
    # Use three balanced source streams. The quartet mates do not
    # enter a forward pass through a different member.
    d=(err+.25*latent+.1*rms(v-y[:,None],eps=.001).mean(1))
    measure=scale.clamp_min(.03)
    if model.style=="NoRate":main=d.mean()
    else:main=.5*d.mean()+.5*(d/measure).mean()
    return main+.04*calibration
