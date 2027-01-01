"""H233. A shared-bank selective reconstruction and matched decision rules.

Only the 16 candidate increments, their diagnostics and per-request
observation-derived alternatives are available here. No data-set key.
"""
import torch,math
from . import bank228 as b,geometry220 as g,panel217 as p
from .design80 import ctr,rms

PRIMARY="Recover233"
COMPETITORS=("DirectTwin","RankTwin","SoftTwin","EvidenceTwin","UpperTwin","PriorTwin","DirectAdapt","Ranked","Fixed")
READS=(PRIMARY,"DirectTwin","RankTwin","SoftTwin","Screened","Intersection","Direct","Rank","Physics","Global")
PROFILE=("dual","scale","spread","signal")
RISK=.10
FIELDS=("screen_raw","screen_relative","rough","spectral","direction","mismatch","physical","guard",
        "intersection_relative","balls","repair","scale","screen_signal","kernel_signal","direction_eligible",
        "boundary","anchor_signal","diameter","correction")


def mix(a,b,u):
    return a+u[:,None]*(b-a)


@torch.no_grad()
def infer(data,extra,nets):
    val,names,info=b.compose(data,extra,nets)
    assert len(names)==len(set(names))
    pick=lambda name:val[:,names.index(name)]
    effect=info[:,4]
    h=g.guard(data)
    i=h[:,:p.K].masked_fill(~data[2][:,:p.K],1.e6).amin(1)
    boundary=(3.*(i-h[:,p.K])).sigmoid()
    # A common rough regime and directional admission rule. A change
    # in the interior decision is the only difference between twins.
    direct=pick("Direct")
    rank=pick("Rank")
    rough=pick("Rough")
    flux=extra["flux"][:,0]
    def apply(x):return mix(mix(x,rough,boundary),flux,effect)
    anchor=pick("Intersection")
    pred=apply(anchor)
    torch.testing.assert_close(pred,pick("FullBoundary"),rtol=2.e-9,atol=1.e-10)
    twins={PRIMARY:pred,"DirectTwin":apply(direct),"RankTwin":apply(rank),
           "SoftTwin":apply(pick("Agreement")),"EvidenceTwin":apply(pick("Evidence")),
           "UpperTwin":apply(pick("Upper")),"PriorTwin":apply(pick("Physics")),
           "SmoothTwin":apply(pick("SoftPrior")),"ActiveTwin":apply(pick("Active")),
           "DirectPair":apply(pick("Fixed")),"TailTwin":apply(pick("Tail")),
           "PureTwin":apply(pick("Pure")),"FreeMix":apply(pick("Sharp")),
           "NoMotion":mix(anchor,rough,boundary),"NoRetreat":mix(anchor,flux,effect),
           "Lean":mix(mix(anchor,pick("Sharp"),boundary),flux,effect),
           "Neutral":mix(mix(anchor,pick("Null"),boundary),flux,effect),
           "SwapSign":-pred}
    # Avoid exact duplicates of the primary and the ablations.
    keep=[k for k,key in enumerate(names)if key not in ("FullBoundary","Boundary","NoSpace")]
    out=torch.cat((torch.stack(list(twins.values()),1),val[:,keep]),1)
    labels=(*twins,*(names[k]for k in keep))
    assert len(set(labels))==len(labels)
    selected=out[:,[labels.index(t)for t in READS]]
    s=data[3]
    raw=s*info[:,8]
    delta=rms(ctr(selected-anchor[:,None]))
    signal=rms(ctr(selected))
    obs=s[:,None].expand_as(signal)
    valid=data[2]
    v=ctr(data[1])
    d=rms(v[:,:,None]-v[:,None,:]).masked_fill(~(valid[:,:,None]&valid[:,None,:]),0.)
    diameter=d.flatten(1).amax(1)
    spread=diameter[:,None].expand_as(signal)
    radius=torch.stack((raw[:,None]+delta,obs,spread,signal),2).clamp_min(1.e-14)
    radius=torch.maximum(radius,obs[...,None]*1.e-8)
    more=torch.stack((boundary,rms(ctr(anchor)),diameter,delta[:,0]),1)
    stats=torch.cat((info,more),1)
    assert radius.isfinite().all() and out.isfinite().all()and stats.size(1)==len(FIELDS)
    return out,labels,radius,stats


def calibrate(y,pred,names,radius):
    # A recording must cover both requests, not only one. The non-iid
    # calibration design supplies a reference operating point, not an
    # exchangeability argument.
    err=rms(ctr(pred[:,[names.index(t)for t in READS]]-y.double()[:,None]))
    score=err[:,:,None]/radius
    a=score.view(-1,2,len(READS),len(PROFILE)).amax(1)
    rank=math.ceil((len(a)+1)*(1.-RISK))
    assert len(a)==320 and rank==289
    factor=a.kthvalue(rank,0).values
    cover=(a<=factor).double().mean(0)
    assert (cover>=rank/len(a)).all()
    return factor,cover


@torch.no_grad()
def witness(data,nets,pred,info):
    # Recreate the exact admitted sets to audit the sufficient premise
    # after lock, including requests where the eventual answer violates it.
    x,_,mask,_=p.geometry(data)
    low,high=(nets[0](x,mask).double()-4.).unbind(-1)
    risk=.65*low+.35*torch.maximum(high,low)
    r=(.82*risk+.18*g.guard(data)).clamp(-17.,3.).exp()
    s=data[3]
    v=ctr(data[1])/s[:,None,None]
    accepted,t=g.restrict(v,mask,r)
    R=t*r
    row=torch.arange(len(v),device=x.device)
    anchor=r.masked_fill(~mask,1.e8).argmin(1)
    residual=rms(v-v[row,anchor][:,None])
    assert ((residual-R).masked_fill(~accepted,0.).amax()<=1.e-9)
    w=g.n.center(v,accepted,R.square(),1.,36)
    assert w.masked_fill(accepted,0.).abs().max()<1.e-14
    z=g.n.mean(v,w)
    # Independent centered-variance identity with no cancellation of
    # distant squared norms in the distance calculation.
    d=rms(v-z[:,None]).square()
    signed=((R.square()-d)*w).sum(1)
    gap=(R.square()-d).masked_fill(~accepted,torch.inf).amin(1)
    diff=(signed-info[:,8].square()).abs()
    assert (diff/(1.+signed.abs())).max()<5.e-8
    assert (signed-gap>=-1.e-8*(1.+signed.abs())).all()
    q=ctr(pred)/s[:,None]
    assert (rms(q-z)/(1.+rms(z))).max()<5.e-8
    assert (accepted.sum(1)==info[:,9]).all()
    # Signed error in response units, no access to external truth.
    return dict(radii=R*s[:,None],accepted=accepted,optimizer=(signed-gap)*s.square(),
                anchor=r[row,anchor]*s,variance=(w*d).sum(1)*s.square(),numeric=diff)
