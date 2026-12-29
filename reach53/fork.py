"""Information in the measured secant about the value of a midpoint."""
import torch
from torch import nn
from torch.nn import functional as F
from .fork_plan import LENGTH,LEARNED,LAYOUTS,INDEX,ORDERS
from .frames import Public
from .operator import dense


def rms(x):
    return (x.square().mean(-1)).sqrt()


def centered(x):
    return x-x.mean(-1,True)


def margin(y,a,b):
    a,b,y=map(centered,(a,b,y))
    first=rms(y-a)
    second=rms(y-b)
    size=rms(b-a)
    return first,second,size


def unit(x):
    # No dependence on an unobserved frame. This is a change of units
    # common to the two possible expenditures.
    v=x[:,:50].reshape(-1,2,25)
    return (rms(v[:,1]-v[:,0])*.5+.03*rms(centered(x[:,:50]))).clamp_min(1.e-12)


def soft(first,second,size):
    denom=size.clamp_min(1.e-25)
    return torch.where(size>0,.5+.5*((first-second)/denom).clamp(-1.,1.),
                       torch.full_like(size,.5))


def prepare(x,labels,a,b):
    first,second,size=margin(labels.double(),a.double(),b.double())
    denom=unit(x.double())+.01  # source-unit floor for quiet common records
    p=soft(first,second,size)
    assert torch.all((first-second).abs()<=size+1.e-10*(1.+first+second))
    # Movement is relative to the observable zero-increment reference.
    activity=(rms(centered(b.double()))-rms(centered(a.double())))/denom
    q=torch.stack((first/denom,second/denom,size/denom,p,activity),1)
    return torch.cat((x,q.float()),1)


def geometry(x):
    code=x[:,50].long()
    ids=torch.as_tensor([INDEX[l,0]for l in LAYOUTS],device=x.device)
    return (code[:,None]==ids).long().argmax(1)


def fixed(bank):
    z=bank[:,LENGTH:]
    u=unit(bank)+.01
    ix=geometry(bank)
    s=(z[:,0]-z[:,1])*u
    values=torch.stack([s[ix==j].double().sum() for j in range(len(LAYOUTS))])
    return (values>0).long()


def variation(x):
    # Short correlation lengths favor measuring the midpoint. Threshold
    # fixed independently of any natural evaluation outcomes.
    a,b=x[:,:25],x[:,25:50]
    return (rms(a-b)<.45*rms(centered(x[:,:50]))).long()


class Clock(nn.Module):
    def __init__(self,kind,d=144):
        super().__init__()
        assert kind in LEARNED
        self.k=kind
        self.chart=Public()
        self.proj=nn.Linear(75,d,bias=False)
        self.local=nn.Linear(72,d,bias=False)
        self.joint=nn.Sequential(nn.Linear(2*d+64,d),nn.LayerNorm(d),nn.SiLU())
        self.update=dense(2*d,d,d)
        self.head=dense(2*d,d,3)

    def features(self,x):
        assert x.shape[1]==LENGTH
        w=x[:,:50].reshape(-1,2,25)
        raw=w-w.mean((1,2),True)
        level=raw.square().mean((1,2),True).clamp_min(1.e-24).sqrt()
        z=raw/level
        dif=z[:,1:]-z[:,:1]
        rate=(dif.square().mean(-1,True)+1.e-6).sqrt()
        v=torch.cat([z,dif/rate],1)
        perm=self.chart.perm.flatten()
        e=v.index_select(2,perm).reshape(len(x),3,8,25).transpose(1,2)
        line=e[:,:,:,:24].reshape(len(x),8,3,4,6)
        slope=torch.diff(line[...,:4],dim=4)
        across=line[...,1:3]-line[...,4:]
        outer=line[...,4:5]-line[...,5:]
        edge=torch.cat([slope,across,outer],4).flatten(2)
        indices=x[:,50].long()
        meta=self.chart.coords.index_select(0,indices).flatten(2)/16.
        clock=torch.cat([x[:,51:52].log()/4.,x[:,54:57],x[:,60:61].log()/4.,x[:,63:66]],1)
        # Sign invariant energies and the alignment of two measured levels.
        power=torch.cat([rate.flatten(1).log()*.25,z.square().mean(-1),
                         (z[:,0]*z[:,1]).mean(1,True),
                         (dif.abs().mean(-1)/rate.flatten(1)),(dif.abs().amax(-1)/rate.flatten(1))],1)
        if self.k=="OnlyClock":power=power*0.
        meta=torch.cat([meta,torch.cat([clock,power],1)[:,None].expand(-1,8,-1)],2)
        a=self.proj(e.flatten(2))
        b=self.local(edge)
        if self.k in ("OnlyClock","Power"):a,b=a*0.,b*0.
        m=b.square().log1p() if self.k=="NoCross" else (a*b).asinh()
        h=self.joint(torch.cat((a.square().log1p(),m,meta),2))
        g=h.mean(1,True).expand_as(h)
        if self.k=="Separate":g=g*0.
        h=h+self.update(torch.cat([h,g],2))
        out=self.head(torch.cat([h.mean(1),h[:,0]],1))
        return out

    def forward(self,x):
        a,b,c=self.features(x).unbind(1)
        if self.k=="DirectLoss":return a-b
        if self.k=="Movement":return c
        return a


def loss(net,batch,weight):
    x=batch[:,:LENGTH]
    first,second,m,p,activity=batch[:,LENGTH:].unbind(1)
    a,b,c=net.features(x).unbind(1)
    k=net.k
    if k=="Regression":return F.mse_loss(a,10.*(first-second))
    if k=="DirectLoss":return .5*(F.mse_loss(a,first)+F.mse_loss(b,second))
    if k=="Win":return F.binary_cross_entropy_with_logits(a,(first>second).float())
    # This control compares amounts of movement without a truth direction.
    if k=="Movement":return F.mse_loss(c,10.*activity)
    target=(first>second).float() if k=="HardVote"else p
    w=torch.ones_like(m) if k=="EqualWeight"else m
    decision=(w*F.binary_cross_entropy_with_logits(a,target,reduction="none")).mean()
    if k=="NoMeasure":return decision
    return decision+.05*F.mse_loss(F.softplus(b),m)


@torch.no_grad()
def orders(nets,x,default):
    assert x.shape[1]==LENGTH
    scores={k:net(x)for k,net in nets.items()}
    assert all(torch.isfinite(v).all()for v in scores.values())
    a={k:(v>0).long()for k,v in scores.items()}
    z=torch.zeros(len(x),dtype=torch.long,device=x.device)
    a.update(Mid=z,Past=z+1,Source=default[geometry(x)],Variation=variation(x))
    return torch.stack([a[k]for k in ORDERS],1)
