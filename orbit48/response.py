"""Group transport of a conditional direction and a signed spatial change.

All 25 sensors remain inputs. A symmetric core has 24 sensors. The 25th
is represented at its correct oriented location, with presence bits.
"""
import torch
from torch import nn
from torch.nn import functional as F
from interval46 import geometry as G,baseline as B

PRIMARY="Vector"
NAMES=(PRIMARY,"Plain","Frame","Uncoupled","NoUnit","NoSign","OddDeep","GroupDeep")
REPLAYS=("Raw","Cut","Firm","Template")


def chart(p):
    def rot(a):return (19-a[1],a[0])
    def reflect(a):return (19-a[0],a[1])
    a=G.points(p)
    y=G.CORE
    def maps(point):
        q=point
        for _ in range(4):
            yield q
            yield reflect(q)
            q=rot(q)
    def applied(c):return list(zip(*(maps(x)for x in c)))
    unique=sorted(set(maps(a[24])))
    assert all(set(v)==set(a[:24])for v in applied(a[:24]))
    assert len(unique)==8 and not set(a[:24])&set(unique)
    obs=[list(map(a.index,v))for v in applied(a[:24])]
    # For each local frame the only off-core observation is stored
    # at the unique index whose transformed location is the actual site.
    side=[v.index(a[24])for v in applied(unique)]
    goal=[list(map(y.index,v))for v in applied(y)]
    return torch.tensor(obs),F.one_hot(torch.tensor(side),8).float(),torch.tensor(goal)


class Reader(B.Objective):
    def __init__(self,p,k):
        super().__init__()
        assert p=="Cross"and k in NAMES
        self.kind=k
        self.mode="Main"
        a,m,t=chart(p)
        if k=="Frame":a,m,t=a[:1],m[:1],t[:1]
        self.register_buffer("index",a.flatten())
        self.register_buffer("mask",m)
        self.register_buffer("back",t.argsort(1))
        self.ng=len(t)
        if k=="OddDeep":
            self.net=B.Reader(p,"DeepONet")
        elif k=="GroupDeep":
            self.trunk=B.block(2,96,64)
            self.body=B.block(168,256,192)
            self.register_buffer("center",(torch.tensor(G.CORE).float()-9.5)/2.)
        else:
            self.encode=nn.Sequential(nn.Linear(168,192),nn.LayerNorm(192),nn.SiLU(),
                                      nn.Linear(192,192),nn.LayerNorm(192),nn.SiLU())
            self.link=nn.Linear(192,96)
            self.head=nn.Sequential(nn.Linear(3*96,192),nn.SiLU(),nn.Linear(192,96))
            self.control=nn.Sequential(nn.Linear(2*96+3*5,128),nn.SiLU(),nn.Linear(128,12))

    def pack(self,b):
        u=b.index_select(2,self.index).view(len(b),5,self.ng,24).transpose(1,2)
        bits=self.mask[None].expand(len(b),-1,-1)
        extra=bits[:,:,None,:]*b[:,None,:,24:]
        v=torch.cat((u,extra),3).flatten(2)
        return v,bits

    def average(self,a):
        # [N,NG,2,H,16] back to global frame.
        idx=self.back[None,:,None,None].expand_as(a)
        return a.gather(-1,idx).mean(1)

    def dispatch(self,x):
        b,s=B.normalize(x)
        v,bits=self.pack(b)
        plus=torch.cat([v,bits],-1)
        minus=torch.cat([-v,bits],-1)
        odd=self.kind!="NoSign"
        inp=torch.cat([plus,minus])if odd else plus
        out=self.encode(inp)
        p=self.link(out)
        if odd:u,w=p.chunk(2); even=.5*(u+w)
        else:even=p
        common=even.mean(1)
        if self.kind=="Uncoupled":common=common*0.
        h=torch.cat([even,common[:,None].expand_as(even)],-1)
        if odd:h=torch.cat([h,h])
        a=self.head(torch.cat([p,h],2)).reshape(len(inp),self.ng,2,3,16)
        if odd:r,t=a.chunk(2);a=.5*(r-t)
        local=a[:,:,0]
        pred,direction=self.average(a).unbind(1)
        disagreement=(local.square().mean((1,3))-pred.square().mean(2)).clamp_min(0.)
        p2=pred.square().mean(2)
        d2=direction.square().mean(2)
        coupling=(pred*direction).mean(2)
        # A conditional subgradient test estimates whether a nonzero
        # change in the proposed direction is preferable to zero.
        signed=coupling/(p2+.0001).sqrt()
        desc=torch.stack([p2,d2,disagreement,coupling,signed],2)
        val=self.control(torch.cat([even.mean(1),even.square().mean(1),desc.flatten(1)],-1))
        raw,logit,merit,cost=val.reshape(len(x),3,4).unbind(2)
        gain=2.*(raw+.65*signed).sigmoid()
        result=pred*gain[:,:,None]
        if self.kind=="Plain":result=pred
        if self.mode=="Raw":result=pred
        if self.mode=="Cut":result=result*(signed>0.)[:,:,None]
        if self.mode=="Firm":result=result*(merit>.25*F.softplus(cost))[:,:,None]
        if self.mode=="Template":result=direction
        return result,s,direction,logit,merit,F.softplus(cost),signed

    def estimate(self,x):
        if self.kind=="OddDeep":
            y,s=self.net.estimate(x)
            return .5*(y-self.net.estimate(-x)[0]),s
        if self.kind=="GroupDeep":
            b,s=B.normalize(x)
            v,bits=self.pack(b)
            y=self.body(torch.cat([v,bits],-1)).reshape(len(x),self.ng,3,64)
            a=y@self.trunk(self.center).T*.125
            return self.average(a[:,:,None])[:,0],s
        return self.dispatch(x)[:2]

    def loss(self,v,_):
        if self.kind in ("OddDeep","GroupDeep","Plain"):return super().loss(v,_)
        pred,s,direction,logit,merit,cost,signed=self.dispatch(v[:,:75])
        y=v[:,75:].reshape(-1,3,16)/s
        e=(torch.square(pred-y).mean(-1)+1.e-5).sqrt()
        h=(y.square().mean(-1)+1.e-5).sqrt()
        win=(e.detach()<h).float()
        skill=(h-e.detach())/(h+e.detach())
        # Euclidean risk uses normalized directions, not a regression of
        # the missing field's amplitude as a surrogate for its direction.
        d=F.mse_loss(direction,y/h[:,:,None])
        if self.kind=="NoUnit":d=d*0.
        q=F.binary_cross_entropy_with_logits(logit,win)
        q=q+F.smooth_l1_loss(merit,skill)+F.smooth_l1_loss(cost,F.relu(-skill))
        return e.mean()+.2*d+.035*q
