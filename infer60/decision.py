"""Forecast the signed value of new observations in a common tangent plane.

For a *source* world let c be the barycenter of the six possible
reconstructions. The only directions with acquisition value lie in the
span of their deviations from c. Decompose norm gain into alignment and a
nonnegative convexity cost. Fit the distribution of displacement mass in
those coordinates using the pilot alone. No candidate readings at decision.
"""
import torch
from torch import nn
import torch.nn.functional as F
from reach53.aperture import COMMON,N,NAMES
from reach53.horizon_policy import public_unit,LENGTH,norm,deviation
from reach53.frontier_policy import OFFSET,L
from reach53.choice import features,FIELDS
from reach53.operator import dense
from reach53.path_policy import channel
from reach53 import gradient_policy as ref

MAIN="Tangent"
NEW=(MAIN,"OnlyAlign","NoBend","OneOrigin","NoEnergyWeight","NoControl","DirectGain")
BASE=("Slack","Floor","CrossGain","Reserve","Relative","Exchange","Paired",
      "Both","Win","Direct","Summary")
METHODS=NEW+BASE
ORDERS=METHODS+NAMES+("Source",)
TAIL=OFFSET+L+N
assert all(m in ref.POLICY for m in BASE)


def measure(y,f,c):
    # Hilbert space dot product is the coordinate mean. At the cusp fix
    # the zero subgradient. No clipping of a negative measured gain.
    diff=f-c
    move=norm(diff)
    err=y[:,None]-c
    length=norm(err)
    align=(diff*err).mean(-1)/length.clamp_min(1.e-30)
    gain=length-norm(err-diff)
    bend=align-gain
    # move = adverse + bend/2 + useful, all nonnegative. Algebraically
    # gain = useful - adverse - bend/2.
    pieces=.5*torch.stack((move-align,bend,move+gain),2)
    return pieces.clamp_min(0.),gain


@torch.no_grad()
def outcomes(batch,pred):
    """Compatible legacy labels and new action labels in the very same rows."""
    val=deviation(pred.double())
    y=deviation(batch[:,-16:].double())
    err=norm(val-y[:,None])
    unit=public_unit(batch.double())[:,None]+.01
    dist=norm(val[:,:,None]-val[:,None])/unit[:,:,None]
    motion=torch.triu_indices(N,N,1,device=batch.device)
    pair=dist[:,motion[0],motion[1]]
    a,_=measure(y,val,val.mean(1,True))
    b,_=measure(y,val,val[:,:1])
    return torch.cat([err/unit,norm(y)[:,None]/unit,dist[:,0],pair,err,
                      a.flatten(1),b.flatten(1)],1).float()


def virtual(z,variant):
    i=TAIL+(3*N if variant=="OneOrigin" else 0)
    m=z[:,i:i+3*N].reshape(-1,N,3)
    if variant=="NoBend":
        m=torch.stack([m[:,:,0]+m[:,:,1],m[:,:,2]*0.,m[:,:,2]],2)
    if variant=="NoEnergyWeight":
        m=m/m.sum((1,2),True).clamp_min(1.e-10)
    return m


class Tangent(nn.Module):
    def __init__(self,name=MAIN,d=144):
        super().__init__()
        assert name in NEW
        self.name=name
        self.state=dense(57,d,d)
        self.shapes=dense(FIELDS+3,d,d)
        self.refine=dense(d,d,d)
        self.pred=nn.Linear(d,3*N)
        self.risk=nn.Linear(d,N)
        self.direct=nn.Linear(d,N)

    def path(self,x):
        # Opposite sign conventions share a representation.
        a,g=channel(x,True)
        g=torch.cat((g[:,:1],g[:,1:2]*0.,g[:,2:3]-g[:,1:2]),1)
        h=.5*(self.state(torch.cat((a,g),1))+self.state(torch.cat((-a,g),1)))
        v=h+self.shapes(torch.cat((features(x),g),1))
        z=v+self.refine(v)
        return self.pred(z).reshape(-1,N,3),self.risk(z),self.direct(z)

    def scores(self,x):
        logits,risk,direct=self.path(x)
        q=logits.flatten(1).softmax(1).reshape(-1,N,3)
        adverse,bend,good=q.unbind(2)
        move=q.sum(2)
        proj=move-2.*adverse
        # Average across all arms is an action-independent control variate.
        value=proj-2.*bend
        if self.name=="OnlyAlign":value=proj
        if self.name=="DirectGain":value=direct
        return value-value.mean(1,True),(-2.*risk.clamp(-4.,4.)).exp()


def model(name):
    if name in NEW:return Tangent(name)
    assert name in BASE
    return ref.build(name)


def objective(net,z,weight=.36):
    base=z[:,:TAIL]
    if net.name not in NEW:return ref.objective(net,base,weight)
    m=virtual(z,net.name)
    logits,risk,direct=net.path(z[:,:LENGTH])
    cost=base[:,LENGTH+1:LENGTH+1+N]
    signal=base[:,LENGTH+1+N:LENGTH+2+N]
    total=cost+signal
    # Integrating mass, rather than counting wins, gives E[gain|pilot]
    # divided by one common positive factor across the six actions.
    mass=m.sum((1,2))
    nll=-(m.flatten(1)*logits.flatten(1).log_softmax(1)).sum(1)
    new=logits.flatten(1).softmax(1).reshape(-1,N,3)
    score=2.*new[:,:,2]-new.sum(2)
    gain=2.*m[:,:,2]-m.sum(2)
    # Direct head has the same population minimizer. The normalization
    # in this loss is shared by all actions within a row.
    u=gain/mass[:,None].clamp_min(1.e-10)
    control=(direct-u).square().sum(1)*mass
    value=(score-u).square().sum(1)*mass
    aux=F.binary_cross_entropy_with_logits(2.*risk,signal/total.clamp_min(1.e-9),
                                           reduction="none")*total
    if net.name=="NoControl":return nll.mean()
    if net.name=="DirectGain":return control.mean()+.002*aux.mean()
    return nll.mean()+1.5*value.mean()+.06*control.mean()+.004*aux.mean()


@torch.no_grad()
def decide(models,x,prior):
    assert x.shape==(len(x),LENGTH)
    picks=[]
    stats=None
    for name in METHODS:
        score,ratio=models[name].scores(x)
        assert torch.isfinite(score).all() and score.shape==(len(x),N)
        picks.append(score.argmax(1))
        if name==MAIN:stats=torch.stack((score,ratio),1)
    const=torch.arange(N,device=x.device)[None].expand(len(x),-1)
    act=torch.cat([torch.stack(picks,1),const,prior[x[:,COMMON].long(),None]],1)
    assert act.shape==(len(x),len(ORDERS)) and torch.isfinite(stats).all()
    return act,stats
