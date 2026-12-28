"""An exterior decision minimizes predicted *paired change in loss*.

Every query is represented by two physical sensor positions. The score
uses the sum and product of position features and ordered law features.
A common space-time prior is optional. During training, all action
losses come from the same source realization and a fixed reader.
"""
import torch
from torch import nn
from .decision import common_features
from .geometry import ACTIVE,PAIRS
from .operator import dense
from .utility import shared
from .source import draw
from .simulation import Solver
import random

POLICY=("Paired","NoPhysics","Direct","NoPairs","NoSignal","Absolute")


def counterfactual_law(design,packet):
    """Unknown signs are integrated out by the exterior-conditioned law bank."""
    g,u,score,variance=design(packet)
    return torch.cat([g,u.flatten(1),score,variance],1)


def public(packet):
    x,d,r,scale=common_features(packet)
    theta=packet[:,70:71].log()*.25
    return torch.cat([x.flatten(1),d.flatten(1),r.log()*.25,theta],1)


def decode(flat):
    g=flat[:,:222]
    u=flat[:,222:222+45*61].view(-1,45,61)
    s=flat[:,-90:-45]
    v=flat[:,-45:]
    return g,u,s,v


class Paired(nn.Module):
    def __init__(self,method,d=128):
        super().__init__()
        assert method in POLICY
        self.method=method
        self.global_net=nn.Sequential(nn.Linear(222,256),nn.LayerNorm(256),nn.SiLU(),
                                      nn.Linear(256,d),nn.LayerNorm(d),nn.SiLU())
        self.channel=dense(7,d,d)
        self.evidence=dense(61,64,64)
        self.individual=dense(2*d,64,1)
        self.pair=dense(3*d+64,96,1)
        self.direct=dense(d,320,45)
        self.register_buffer("members",torch.as_tensor(PAIRS),persistent=False)
        # Coordinates are in the same units as the target pitch.
        coords=torch.tensor([l.sites()for l in ACTIVE],dtype=torch.float32)+.5
        steps=torch.tensor([l.step for l in ACTIVE],dtype=torch.float32)
        a=coords[:,23:]/18.
        scale=(a*a).sum(2,True).sqrt()
        dist=torch.cdist(a,coords[:,:23]/18.).amin(2,True)
        geom=torch.cat([a,scale,dist,2*a[...,:1]*a[...,1:],
                        a[...,:1]**2-a[...,1:]**2,steps[:,None,None].expand(-1,10,1)*.5],2)
        self.register_buffer("candidates",geom,persistent=False)

    def forward(self,code,flat):
        g,u,s,v=decode(flat)
        k=self.method
        if k in ("NoPhysics","Direct"):
            g=torch.cat((g[:,:118],g[:,118:156]*0.,g[:,156:]),1)
            u=u*0.
        elif k=="NoSignal":
            g=torch.cat((g[:,:116]*0.,g[:,116:118],g[:,118:156]*0.,g[:,156:]),1)
            u=u*0.
        h=self.global_net(g)
        geom=self.candidates.index_select(0,code)
        state=self.channel(geom)
        values=self.individual(torch.cat([state,h[:,None].expand_as(state)],2)).squeeze(-1)
        first=state.index_select(1,self.members[:,0])
        second=state.index_select(1,self.members[:,1])
        obs=self.evidence(u)
        joint=self.pair(torch.cat([first+second,first*second,h[:,None].expand_as(first),obs],-1)).squeeze(-1)
        linear=values.index_select(1,self.members[:,0])+values.index_select(1,self.members[:,1])
        fixed=self.direct(h)
        if k=="Direct":return fixed
        if k=="NoPairs":return linear
        return linear+joint+.25*fixed

    def loss(self,batch):
        code=batch[:,0].long()
        features=batch[:,1:-47]
        costs=batch[:,-47:-2]
        scale=batch[:,-2:-1].clamp_min(.0001)
        relative=batch[:,-1:].clamp_min(.0001)
        pred=self(code,features)
        # Normalization is shared across all 45 actions. The response
        # is the actual reduction, positive if better than action 0.
        denom=relative if self.method!="Absolute"else scale
        delta=(costs[:,:1]-costs)/denom
        equal=delta-delta.mean(1,True)
        truth=50.*equal.clamp(-1.5,1.5)
        centered=pred-pred.mean(1,True)
        return torch.nn.functional.smooth_l1_loss(centered,truth,beta=.75)


def loss(policy,batch,weight):
    return policy.loss(batch)


def numeric_active(slot,stage,block,n,device):
    # A fresh draw from one of the three physical source simulators.
    seed=910000000+stage*1000000+slot*10000+block*32
    rng=random.Random(seed)
    model=Solver(seed,n,side=128,device=device)
    m=(block+slot)%8
    if m<4:
        q=model.wave(rng.choice([3,5,7,9,13]),rng.randrange(24,120),rng.randrange(3))
    elif m<6:
        q=model.tracer(rng.choice([2,4,6,9]),rng.randrange(18,55),rng.randrange(3))
    else:q=model.active(rng.choice([4,7,10,14,19]),rng.randrange(28,76))
    assert torch.isfinite(q).all()and q.abs().max()<=100.
    return q


def read_all(q,l,reps,seed):
    from .geometry import CORE
    n,_,h,w=q.shape
    device=q.device
    gen=torch.Generator(device=device).manual_seed(seed)
    def sample(top):return torch.randint(top,(n,reps,1),generator=gen,device=device)
    def u():return torch.rand(n,reps,1,generator=gen,device=device)
    x,y=sample(h),sample(w)
    pitch=sample(3)+1
    tick=4+sample(7)
    def gather(points,offsets):
        xy=torch.tensor(points,device=device)
        a=(x+pitch*xy[:,0])%h
        b=(y+pitch*xy[:,1])%w
        t=tick+torch.tensor(offsets,device=device)
        i=torch.arange(n,device=device)[:,None,None,None]
        m=q[i,t[...,None],a[:,:,None],b[:,:,None]]
        return m.flatten(0,1)
    o=gather(l.sites(),l.times())
    dy=torch.diff(gather(CORE,(-1,0)),dim=1)
    t=(u()*4.6-4.).exp().flatten(0,1)
    noise=torch.randn(o.shape,device=device,generator=gen)
    jitter=(u()*9.-12.).exp().flatten(0,1)[:,None]
    o=o+noise*jitter*o[:,:,:23].flatten(1).std(1)[:,None,None]
    return o,dy,t


def collect(stage,slot,device="cuda",blocks=8,n=128,repetitions=4):
    # Each numerical simulation is paired with a fresh analytic stratum.
    for block in range(blocks):
        q=numeric_active(slot,stage,block,n,device)
        for i,l in enumerate(ACTIVE):
            seed=946000000+1000000*stage+slot*10000+block*20+2*i
            yield l,read_all(q,l,repetitions,seed)
            fam=(block*5+i*7+slot)%16
            yield l,draw(l,n*repetitions,fam,seed+1,device)


@torch.no_grad()
def paired_labels(reader,design,source,device="cuda",chunk=1024):
    from .utility import paired
    rows=[]
    for l,(o,y,t)in source:
        common=shared(o,t,l)
        info=counterfactual_law(design,common)
        targets=paired(reader,o,y,t,l,cap=chunk)
        # For Absolute, normalize using the stratum's mean prediction cost.
        relative=targets.mean(1,True)
        scale=relative.mean().expand_as(relative)
        rows.append(torch.cat([common[:,69:70],info,targets,scale,relative],1))
    result=torch.cat(rows)
    if result.shape[1]!=3105 or not torch.isfinite(result).all():
        raise ValueError(("paired labels",result.shape))
    return result


def fixed(calibration):
    x=calibration[:,-47:-2]
    layout=calibration[:,0].long()
    counts=torch.bincount(layout,minlength=6)
    assert torch.all(counts>0)
    return torch.stack([x[layout==i].mean(0).argmin()for i in range(6)])


@torch.no_grad()
def choices(policies,default,code,info):
    g,u,s,d=decode(info)
    idx={"Original":code*0,"Law":s.argmax(1),"Variance":d.argmax(1),
         "Fixed":default.index_select(0,code)}
    for k,net in policies.items():
        idx[k]=torch.cat([net(a,b).argmax(1)for a,b in zip(code.split(512),info.split(512))])
    return idx


@torch.no_grad()
def assess(data,default,policies):
    idx=choices(policies,default,data[:,0].long(),data[:,1:-47])
    L=data[:,-47:-2]
    out={k:float(L.gather(1,v[:,None]).double().mean())for k,v in idx.items()}
    out.update(Uniform=float(L.double().mean()),Privileged=float(L.min(1).values.double().mean()))
    return out
