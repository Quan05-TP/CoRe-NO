"""Learn realized changes in loss for six competing equally priced purchases."""
import torch
from torch import nn
from torch.nn import functional as F
from .aperture import N,NAMES,COMMON
from .aperture_source import choose
from .operator import dense

POLICY=("Both","Average","Paired","Direct","Win","Movement","Summary","Pooled")
ORDERS=POLICY+NAMES+("Source",)
LENGTH=COMMON+2


def norm(z):
    return z.square().mean(-1).sqrt()


def deviation(z):
    return z-z.mean(-1,True)


def public_unit(x):
    w=x[:,:COMMON].reshape(len(x),3,9)
    return norm(w.diff(dim=1).flatten(1))+.03*norm(deviation(x[:,:COMMON]))


@torch.no_grad()
def trial(batch,net):
    # Only offline source outcomes use hidden labels and all options.
    pred=[]
    for a in range(N):
        which=torch.full((len(batch),),a,device=batch.device,dtype=torch.long)
        pred.append(net(choose(batch,which)))
    out=deviation(torch.stack(pred,1).double())
    y=deviation(batch[:,-16:].double())
    scale=public_unit(batch.double())+.01
    raw=norm(y[:,None]-out)
    loss=raw/scale[:,None]
    motion=norm(out-out[:,:1])/scale[:,None]
    energy=norm(y)/scale
    assert ((loss-loss[:,:1]).abs()<=motion+1.e-9).all()
    return torch.cat([loss,energy[:,None],motion,raw],1).float()


@torch.no_grad()
def counterfactuals(bank,net,chunk=1024):
    assert len(bank)%2==0
    # Generation alternates analytic and numerical independent rows.
    strat=torch.arange(len(bank),device=bank.device)%2
    target=torch.cat([trial(q,net)for q in bank.split(chunk)])
    table=torch.cat([bank[:,:LENGTH],strat[:,None].float(),target],1)
    assert table.shape[1]==LENGTH+2+3*N and torch.isfinite(table).all()
    return table


def source_rule(rows):
    return torch.stack([rows[rows[:,COMMON]==k,-N:].sum(0).argmin()for k in range(3)])


class Choose(nn.Module):
    def __init__(self,name,d=144):
        super().__init__()
        assert name in POLICY
        self.name=name
        self.regress=dense(94,d,d)
        self.refine=dense(d,d,d)
        self.output=nn.Linear(d,2*(3*N+1))

    def feature(self,obs):
        assert obs.ndim==2 and obs.shape[1]==LENGTH
        x=obs[:,:COMMON]
        w=deviation(x)
        z=w/norm(w).clamp_min(1.e-10)[:,None]
        step=obs[:,-1].log()*.25
        g=obs[:,COMMON]*.5
        vel=z.reshape(-1,3,9).diff(dim=1).flatten(1)
        magnitude=norm(vel).clamp_min(1.e-5)
        v=vel/magnitude[:,None]
        p=torch.cat([z,v],1)
        # Sign invariant features without knowing physics, grid pitch or absolute time.
        broad=torch.stack((g,step,.25*magnitude.log(),(v[:,:9]*v[:,9:]).mean(1)),1)
        direction=torch.cat((p.square().log1p(),(p*p.roll(1,1)).asinh()),1)
        if self.name=="Summary":direction=direction*0.
        return torch.cat([broad,direction],1)

    def outputs(self,x):
        s=self.regress(self.feature(x))
        y=self.output(s+self.refine(s)).reshape(len(s),2,-1)
        return y[:,:,:N],F.softplus(y[:,:,N:2*N]),F.softplus(y[:,:,2*N:])

    def scores(self,x):
        a,b,c=self.outputs(x)
        # Last entry in c is estimated target norm. Loss / target
        # scale is invariant to the common physical measurement units.
        risk=c.mean(1)
        ratio=risk[:,:N]/risk[:,N:].clamp_min(1.e-5)
        if self.name=="Movement":return a.mean(1),ratio
        if self.name in ("Direct","Win"):return a.mean(1),ratio
        if self.name in ("Paired","Summary"):gain=a
        else:gain=a.tanh()*b
        u=gain.amin(1)if self.name=="Both"else gain.mean(1)
        return torch.cat((u[:,:1]*0.,u[:,1:]),1),ratio

    def forward(self,x):return self.scores(x)[0].argmax(1)


def objective(net,row,weight=.36):
    x=row[:,:LENGTH]
    s=row[:,LENGTH].long()
    y=row[:,LENGTH+1:LENGTH+1+N]
    m=row[:,LENGTH+2+N:LENGTH+2+2*N]
    delta=y[:,:1]-y
    a,b,c=net.outputs(x)
    mask=torch.stack([1-s,s],1).to(x.dtype)
    if net.name in ("Pooled","Direct","Win","Movement","Paired","Summary"):
        mask=mask*0.+.5
    err=lambda v:(mask*v.mean(-1)).sum(1).mean()
    target=row[:,LENGTH+1:LENGTH+N+2]
    aux=err((c-target[:,None]).square())
    if net.name=="Win":
        winner=y.argmin(1)[:,None].expand(-1,2).flatten()
        loss=F.cross_entropy(a.reshape(-1,N),winner)
    elif net.name=="Direct":loss=err((a+y[:,None]).square())
    elif net.name=="Movement":loss=err((a-m[:,None]).square())
    elif net.name in ("Paired","Summary"):loss=err((a-delta[:,None]).square())
    else:
        # The normalized direction has a bounded soft target. For a
        # stratum its movement-weighted optimum times E[m] gives E[delta].
        sign=delta/m.clamp_min(1.e-7)
        label=.5+.5*sign.clamp(-1.,1.)
        ce=F.binary_cross_entropy_with_logits(2*a,label[:,None].expand_as(a),reduction="none")
        loss=err(m[:,None]*ce)
    return loss+.15*err((b-m[:,None]).square())+.08*aux


@torch.no_grad()
def decide(models,x,prior):
    assert x.ndim==2 and x.shape[1]==LENGTH
    orders=[]
    risks=[]
    for method in POLICY:
        score,risk=models[method].scores(x)
        assert torch.isfinite(score).all()and torch.isfinite(risk).all()
        orders.append(score.argmax(1))
        risks.append(risk)
    z=torch.arange(N,device=x.device)[None].expand(len(x),N)
    chosen=torch.cat((torch.stack(orders,1),z,prior[x[:,COMMON].long(),None]),1)
    assert chosen.shape==(len(x),len(ORDERS))
    return chosen,torch.stack(risks,1)
