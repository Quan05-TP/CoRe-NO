"""Out-of-sample verification of the direction and step size of a proposed update.

An independent bank of complete simulations is exposed to a fixed
decision rule. The offline evidence consists of factual outcomes of
that rule, including its failures. No such outcomes are observed at
test time. The grid includes doing nothing and never flips the sign.
"""
import torch
from . import risk

GRID=(0.,.0625,.125,.25,.375,.5,.625,.75,.875,1.,1.125,1.25,1.5,1.75)
EXACT=GRID.index(1.)


def bounds(action,t,actual):
    # Cost is the displacement length on a source case, measured in
    # local units. Triangle inequality bounds either sign of advantage.
    a=risk.rms(action)
    y=risk.rms(actual)
    z=risk.rms(t[:,None,None]*action[None]-actual[None]).squeeze(-1).T
    return y-z,a*t[None]


def describe(ctx,p,stats):
    # Shared low-dimensional reliability coordinates. The relative
    # weights are fixed before release. Do not use seed or family ID.
    parts,catalog,arrive,(info,d)=ctx
    ge=parts[0]
    u=ge[:,:1].clamp_min(1.e-20)
    q=p/u
    s=risk.rms(q)
    f=stats[:,:7].double()
    key=torch.cat([.66*info[:,0:3],.41*info[:,4:9],.40*info[:,9:12],
       .27*info[:,13:16],.40*info[:,19:22],
       .78*ge[:,2:6],1.3*f[:,:1],.52*(4.*f[:,1:3]).asinh(),
       .57*f[:,3:4],.19*f[:,5:6].log1p(),.66*f[:,6:7].sqrt(),
       .52*(4.*s).asinh(),.34*risk.corr(p.double(),catalog[0].double()),
       .33*risk.corr(p.double(),parts[6][:,38:54].double()),.28*risk.corr(p.double(),arrive[0].double()),
       1.4*(.57*catalog[4]+.43*catalog[5]).sqrt()],1).clamp(-8.,8.)
    return key,(u*(.70+.25*s).clamp(.55,5.))


def verify(ctx,p,stats,y,top=144):
    # Prefix = leave-simulation-out verification records. Suffix =
    # independent queries. Every coordinate in the application path
    # is derived from the current exterior and the frozen rule.
    n=len(y)
    keys,unit=describe(ctx,p,stats)
    assert n<len(keys)and len(keys)==len(p)
    grid=keys.new_tensor(GRID)
    q=p[:n]/unit[:n]
    gains,cost=bounds(q,grid,y.double()/unit[:n])
    hit=(gains>0.).to(keys)
    table=torch.cat([gains,cost,hit],1)
    z=keys[:n]
    outputs=[]
    for a in keys[n:].split(416):
        d=a.square().sum(1,True)+z.square().sum(1)[None]-2.*a@z.T
        v,ix=d.topk(min(top,n),largest=False,sorted=True)
        v=v.clamp_min(0.)
        sig=.48+.135*(v[:,min(19,n-1):min(19,n-1)+1]-v[:,:1])
        w=torch.softmax(-.5*v/sig,1)
        summary=(w[:,None]@table[ix])[:,0]
        gain,charge,prob=summary.chunk(3,1)
        spread=w.square().sum(1,True)
        # Contamination budget on outcomes at the source neighbors.
        # It is a sensitivity assumption, not a coverage guarantee.
        eps=(.025+.085*spread.sqrt()+.012*v[:,:1]).clamp_max(.48)
        def select(g):
            j=g.argmax(1,keepdim=True)
            return torch.cat([grid[j],prob.gather(1,j),gain.gather(1,j),
                              charge.gather(1,j)],1)
        take=lambda t:t[:,EXACT:EXACT+1]
        base=torch.cat([take(prob),take(gain),take(charge),v[:,:1],spread,eps],1)
        adjusted=select(gain)
        robust=select((1.-eps)*gain-eps*charge)
        outputs.append(torch.cat([base,adjusted,robust],1))
    data=torch.cat(outputs)
    assert data.shape==(len(p)-n,14) and torch.isfinite(data).all(),(data.shape,torch.where(~torch.isfinite(data))[0][:5])
    return data[:,6:7]*p[n:],data[:,10:11]*p[n:],data
