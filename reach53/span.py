"""Development alternative. Buy one older record of 25 exterior readings.

Recent frames are shared across all alternatives. Neither candidates nor
an internal value are visible when the acquisition decision is made.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .geometry import CORE,Layout
from .source import INDEX
from .frames import Public, risk
from .recovery import Step
from .operator import dense

LAYOUTS=tuple(Layout(gap=g,spacing=s) for g in (4,8,14) for s in (1,2))
DELAYS=(2,3,4,5,6)
WINDOWS=len(DELAYS)


def public(obs,clock,layout):
    assert layout in LAYOUTS and obs.ndim==3 and obs.shape[1:]==(2,25)
    assert clock.shape==(len(obs),7)
    # Encode elapsed time relative to the most recent step. Archive
    # metadata are public, all scalar values beyond the 50 are withheld.
    dt=clock[:,6:7]-clock[:,5:6]
    ratios=(clock[:,6:7]-clock[:,:5].flip(1))/dt
    code=torch.full_like(dt,INDEX[layout,0])
    return torch.cat((obs.flatten(1),code,dt,ratios),1)


def purchase(context,order,value):
    # One older *record* only after the order has been placed.
    assert value.shape==(len(context),25)
    assert context.shape[1]==57 and order.shape==(len(context),)
    delay=context[:,52:].gather(1,order[:,None])
    return torch.cat((value,context[:,:52],delay),1)


def dataset(history,clock,layout,y):
    """Archive manager on the source side. Never a model input."""
    n=len(history)
    assert history.shape==(n,7,25) and y.shape==(n,16)
    context=public(history[:,-2:],clock,layout)
    return torch.cat((context,history[:,:5].flip(1).flatten(1),y),1)


def reveal(pool,orders):
    assert pool.shape[1]==198
    perm=orders.view(-1,1,1).expand(-1,1,25)
    value=pool[:,57:182].reshape(-1,5,25).gather(1,perm)[:,0]
    return purchase(pool[:,:57],orders,value)


def archive_rows(path,device):
    # Old cohorts only. One fixed terminal time. No reserved panels.
    q=dict(np.load(path,allow_pickle=False))
    locations={tuple(x):i for i,x in enumerate(q.pop("sites"))}
    target=[locations[x] for x in CORE]
    for name,w in q.items():
        dt=84./55. if name.startswith("Buoyant")else 2./101.
        for layout in LAYOUTS:
            keep=[locations[tuple(x)] for x in layout.xy()]
            x=torch.tensor(w[...,keep].reshape(-1,7,25),device=device,dtype=torch.float32)
            t=(torch.arange(7,dtype=x.dtype,device=device)*dt).expand(len(x),7)
            v=np.diff(w[...,target],axis=-2)[...,-1,:].reshape(-1,16)
            y=torch.as_tensor(v,device=device,dtype=torch.float32)
            yield name[:-1],int(name[-1]),layout,dataset(x,t,layout,y)


def channels(x):
    # Two local secants with unequal intervals. Never approximate the
    # long difference as if it came from a single native tick.
    n=len(x)
    obs=x[:,:75].reshape(n,3,25)
    span=x[:,77:78]
    mu=obs.mean((1,2),True)
    a=obs-mu
    scale=a.square().mean((1,2),True).clamp_min(1.e-28).sqrt()
    z=a/scale
    far=(z[:,1]-z[:,0])/(span-1.).clamp_min(.01)
    near=z[:,2]-z[:,1]
    rate=(near.square().mean(-1,True)+4.e-6).sqrt()
    d=torch.stack((far,near),1)/rate[:,None]
    blank=torch.zeros_like(d)
    frames=torch.cat((blank,z,blank,d),1)
    t=torch.cat((x[:,76:77].log()/4.,span.log()/2.,rate.log()*.25,
                 (d[:,0].square().mean(1,True)+.001).log()*.125),1)
    return frames,x[:,75].long(),t,scale.flatten(1)*rate


READERS=("History","Recent","Separate","Clockless","Signed","Trunk")
SELECTORS=("Value","Robust","Fraction","Samples","Confidence","Linear","OnlyClock")


class Readout(nn.Module):
    """Joint use of near and older secants. At inference one purchased packet."""
    def __init__(self,kind,d=176):
        super().__init__()
        assert kind in READERS
        self.kind=kind
        self.public=Public()
        self.base=nn.Linear(513,d,bias=False)
        self.front=nn.Linear(54,d,bias=False)
        self.init=dense(2*d+79,d,d)
        self.one,self.two=Step(d),Step(d)
        self.propagate=nn.Linear(d*2,d,bias=False)
        self.coords=dense(d+79,d,d)
        self.vote=nn.Linear(d,16)
        self.signed=nn.Linear(d,16,bias=False)
        self.local=nn.Linear(d,16,bias=False)
        self.free=nn.Sequential(nn.Linear(592,384),nn.LayerNorm(384),nn.SiLU(),
                                nn.Linear(384,384),nn.LayerNorm(384),nn.SiLU(),nn.Linear(384,16))
        if kind=="Trunk":
            del self.base,self.front,self.init,self.one,self.two,self.propagate
            del self.coords,self.vote,self.signed,self.local
        else:del self.free

    def forward(self,packet):
        assert packet.shape[1]==78
        v=self.kind
        if v=="Recent":
            # Do not let a dropped value affect the normalizer.
            packet=torch.cat([packet[:,25:50],packet[:,25:77],packet[:,77:78]*0.+2.],1)
        if v=="Clockless":
            packet=torch.cat([packet[:,:77],packet[:,77:78]*0.+2.],1)
        raw,code,t,s=channels(packet)
        m=torch.ones_like(raw[:,:5])
        q,g,edge,_=self.public.orient(raw,m,code,t)
        f=torch.cat((q,edge),-1)
        def undo(y):
            return self.public.undo(y.unsqueeze(2)).squeeze(2)
        if v=="Trunk":
            a,b=self.free(torch.cat([torch.cat((f,g),2),torch.cat((-f,g),2)])).chunk(2)
            return undo((a-b)*.5).mean(1)*s
        a=self.base(f)
        b=self.front(q.view(len(q),8,9,25)[...,:6].flatten(2))
        h=self.init(torch.cat([a.square().log1p(),(a*b).asinh(),g],-1))
        x,h=self.one(a,h,"RelayPlain")
        x,h=self.two(x,h,"RelayPlain")
        e=self.coords(torch.cat([h,g],2)).tanh()
        rec=self.propagate(torch.cat([x,b],-1))
        local=self.local(b*(1.+e))
        if v=="Signed":
            pred=self.signed(x+0.*rec)+local
        else:
            pred=self.signed(x+e*rec)+local
        if v=="Separate":
            # Force the mean and the two directional slopes to depend on
            # pooled signed paths. Preserve the spatial residual per view.
            modes=undo(pred)@self.public.unit
            pooled=undo(self.vote(h)).mean(2,True).softmax(1)
            y=(pooled*modes[:,:,:3]).sum(1)@self.public.unit[:,:3].T
            fine=modes[:,:,3:]@self.public.unit[:,3:].T
            v=(fine*undo(self.vote(h)).softmax(1)).sum(1)
            projection=(v@self.public.unit[:,3:])@self.public.unit[:,3:].T
            return (y+projection)*s
        return (undo(pred)*undo(self.vote(h)).softmax(1)).sum(1)*s


def read_loss(reader,batch,weight):
    x,y=batch[:,:78],batch[:,78:]
    gain=(x[:,50:75]-x[:,25:50]).square().mean(1,True).clamp_min(1.e-20).sqrt()
    pred=reader(x)
    bound=torch.maximum(gain,y.square().mean(1,True).sqrt()/12.)
    residual=(y-pred)/bound
    delta=residual-residual.mean(1,True)
    return (.8*risk(delta,0.)+.2*risk(residual,0.)).mean()


def normalized(context):
    values=context[:,:50].reshape(-1,2,25)
    diff=values[:,1]-values[:,0]
    x=values-values.mean((1,2),True)
    scale=x.square().mean((1,2),True).clamp_min(1.e-28).sqrt()
    power=diff.square().mean(1,True).clamp_min(1.e-26).sqrt()
    return torch.cat((x/scale,(diff/power)[:,None]),1),power,scale[:,0]


def score(y,p):
    q=y-p
    return .8*torch.linalg.vector_norm(q-q.mean(-1,True),dim=-1)/4.+.2*torch.linalg.vector_norm(q,dim=-1)/4.


class Selector(nn.Module):
    """One score per eligible delay. Excludes all candidate values."""
    def __init__(self,kind,d=144):
        super().__init__()
        self.kind=kind
        if kind not in SELECTORS:raise ValueError(kind)
        self.public=Public()
        self.pre=nn.Linear(75,d,bias=False)
        self.h=dense(d+54,d,d)
        self.joint=dense(d*2+4,144,64)
        self.score=nn.Linear(64,1)
        self.linear=nn.Linear(d,5)
        if kind=="Linear":del self.joint,self.score
        else:del self.linear

    def forward(self,context):
        assert context.shape[1]==57
        values,power,scale=normalized(context)
        tag=context[:,50].long()
        v=values.index_select(2,self.public.perm.flatten()).reshape(len(tag),3,8,25)
        z=self.pre(v.transpose(1,2).flatten(2)).square().log1p()
        pos=self.public.coords.index_select(0,tag)/16.
        t=context[:,51:52].log()
        level=(power/scale).clamp_min(1.e-10).log()
        delays=context[:,52:]
        if self.kind=="OnlyClock":z=z*0.;level=level*0.
        signature=torch.cat((t,level,t.square()*.1,level.tanh()),1)
        h=self.h(torch.cat((z,pos.flatten(2),signature[:,None].expand(-1,8,-1)),2))
        if self.kind=="Linear":return self.linear(h.mean(1))
        pooled=torch.cat((h.mean(1),h.square().mean(1).log1p()),1)
        time=torch.stack((delays.log(),delays/6.,delays.reciprocal(),
                          (delays*level.exp()).log1p()),2)
        return self.score(self.joint(torch.cat((pooled[:,None].expand(-1,5,-1),time),2))).squeeze(-1)


def value_loss(selector,batch,weight):
    """Fit E[(mean loss - loss_a) / common observable scale | common]."""
    x,y=batch[:,:57],batch[:,57:62]
    p=selector(x)
    k=selector.kind
    if k=="Samples":
        # Direct action classification can target win probability instead.
        return nn.functional.cross_entropy(p,y.argmin(-1))
    if k=="Confidence":
        return nn.functional.binary_cross_entropy_with_logits(p,(y<y.mean(1,True)).float())
    delta=(y.mean(1,True)-y)
    if k=="Fraction":delta=delta/y.mean(1,True).clamp_min(.00001)
    z=(p-p.mean(1,True))-8.*delta
    if k in ("Fraction","Robust"):
        return nn.functional.smooth_l1_loss(z,torch.zeros_like(z))
    return z.square().mean()


def read_train(pool,seed):
    order=torch.randint(WINDOWS,(len(pool),),device=pool.device,
                        generator=torch.Generator(device=pool.device).manual_seed(seed))
    return torch.cat([reveal(pool,order),pool[:,182:]],1)


@torch.no_grad()
def action_costs(reader,pool,batch=512):
    rows=[]
    for q in pool.split(batch):
        pred=torch.stack([reader(reveal(q,torch.full((len(q),),j,dtype=torch.long,
                                                       device=pool.device)))for j in range(WINDOWS)],1)
        y=q[:,None,182:]
        loss=score(y,pred)
        residual=y-pred
        spatial=torch.linalg.vector_norm(residual-residual.mean(-1,True),dim=-1)/4.
        full=torch.linalg.vector_norm(residual,dim=-1)/4.
        rows.append(torch.stack((loss,spatial,full),2))
    return torch.cat(rows)


@torch.no_grad()
def payoff(reader,pool):
    x=pool[:,:57]
    _,power,scale=normalized(x)
    # A function of public observations alone. This is crucial for the
    # expected-utility interpretation. If the record is exactly constant
    # the lower bound also keeps the units finite.
    normalizer=torch.maximum(power,scale*.08).clamp_min(1.e-4)
    costs=action_costs(reader,pool)[:,:,0]
    return torch.cat((x,costs/normalizer),1),costs
