"""Transfer a response only where independent external tests support it.

Pooled average-risk stacking is the transfer proposal. Verify a proposed
direction separately by blocked cross-validation and detect support shift
in normalized signed fields and their physical units. All calibration data
are exterior to the same hole as the query.
"""
import torch
from . import bank68 as old,moments68 as games
from .bank68 import (ANCHORS,Bank,weights,mix,join,forms,center,size,split_half,
        unsplit,sketch,local,CANDIDATES,TINY)

PRIMARY="Screened"
CHOICE="ScreenValue"
NEW=(PRIMARY,"NoShift","NoTransferCheck","OnlyCheck","NoScaleCheck","NoAngleCheck",
     "WorstMap","MeanMap","Unscreened","BrokenPairs")
OTHER_SCREEN=tuple("Screen"+k for k in ANCHORS[1:])
METHODS=NEW+old.METHODS+OTHER_SCREEN
OTHERS=OTHER_SCREEN
DESIGNS=(CHOICE,"NoPriorValue","NoShiftValue","MeanValue","WorstValue","NoDesignCheck",
         "FixedProxy","BrokenPolicy","OptimisticMap","MeanMapChoice","WorstMapChoice")
DECISIONS=DESIGNS+old.DECISIONS
EVIDENCE=("step","shape","scale","transfer","value","radius","confidence","shift",
          "law_error","lower","upper","recoverable","weight")
assert len(METHODS)==len(set(METHODS))
assert len(DECISIONS)==len(set(DECISIONS))


def shift(p,q):
    """A shape and an amplitude test against the support itself.

    Pairwise distances and the reference scale depend only on the
    exterior support. No query is used as a covariate for another query.
    """
    b,t,m=p.shape
    assert m==q.shape[-1] and m in (27,75)
    def describe(x):
        z=x[...,:27]
        u=sketch(z)
        if m==75:
            v=center(x-x[...,:1])
            v=v/v.square().sum(-1,True).clamp_min(TINY).sqrt()
            u=torch.cat((u[...,:-1],v,u[...,-1:]),-1)
        d=size(center(x-x[...,:1]))
        c=z.unflatten(-1,(3,9)).diff(dim=-2)
        rate=size(c.flatten(-2))
        scale=(rate+.03*d).clamp_min(TINY)
        return u,scale
    def dist(u,v):
        a=u[:,:,:-1]
        d=v[:,:,:-1]
        temp=(u[:,:,-1:]-v[:,:,-1].unsqueeze(1)).square()
        dd=(a.square().sum(-1,True)+d.square().sum(-1).unsqueeze(1)-
              2.*(a@d.transpose(1,2)).abs()).clamp_min(0.)
        return (dd+temp).sqrt()
    f,u=describe(p)
    v,s=describe(q)
    d=dist(f,f)
    j=torch.arange(t,device=p.device)
    side=(j%8)//4
    # Full calibration requires disjoint sides. For the nested diagnostic
    # of one side only, use calibration windows distinct in time.
    if t==16:side=j//4
    d=d.masked_fill(side[:,None]==side[None,:],float("inf"))
    reference=d.amin(-1).quantile(.80,dim=1,keepdim=True).clamp_min(.2)
    at=dist(v,f).amin(-1)
    shape=((at/reference-1.).relu().square()*-3.).exp()
    s0,s1=u.amin(1,True),u.amax(1,True)
    over=torch.maximum(s/(s1*1.8),s0/(s*1.8))
    magnitude=over.clamp_min(1.).reciprocal()
    assert magnitude.shape==shape.shape==q.shape[:2]
    return shape,magnitude,at


def guard(h,y,a):
    """Exact line search on the exterior validation grid including t=0.

    For each time and each side separately compute the realized benefit
    curve. Keep a common step that tolerates a fraction of worst-group
    shift, relative to the anchor. This is an estimated certificate on
    proxy measurements only.
    """
    n,t,k=y.shape
    assert t==32 and k==16
    ref=center(y-a)
    direction=torch.stack([center(h[m]-a)for m in ("Time","Side")],1)
    steps=y.new_tensor((0.,.125,.25,.375,.50,.625,.75,.875,1.))
    # Exact RMS along each ray from its three scalar quadratic coefficients.
    e0=ref.square().mean(-1)[:,None,:,None]
    e1=(ref[:,None]*direction).mean(-1)[...,None]
    e2=direction.square().mean(-1)[...,None]
    risk=(e0+steps*(e2*steps-2.*e1)).clamp_min(0.).sqrt()
    benefit=e0.sqrt()-risk
    rate=size(center(y)).mean(1,True).clamp_min(TINY)
    time=benefit[:,0].view(n,4,8,-1).mean(2)
    side=benefit[:,1].view(n,4,2,4,-1).mean((1,3))
    agg=benefit.mean((1,2))/rate
    adverse=torch.minimum(time.amin(1),side.amin(1))/rate
    value=.82*agg+.18*adverse-.002*steps.square()
    # Resolve ties toward the smaller movement.
    best,index=value.max(-1,True)
    return steps[index],best,agg[:,-1:],adverse[:,-1:]


def held(bank,q,y,a,b):
    _,h,z,_=forms(bank,q,y,a,b)
    avg=weights(h,y,robust=False)[0]
    suggestion=mix(avg,z)
    observed={k:mix(avg,f)for k,f in h.items()}
    return suggestion,observed,avg


def apply_rule(h,y,a,b,suggest,tests):
    factor,value,raw,adverse=guard(h,y,a)
    shape,amplitude,distance=tests
    support=shape*amplitude
    move=center(suggest-b)
    # Preserve the source mean. The guard score uses the centered norm.
    def blend(step):return b+step[...,None]*move
    used=support*factor
    z={PRIMARY:blend(used),"NoShift":blend(factor),"NoTransferCheck":blend(support),
       "OnlyCheck":blend((factor>0.).double()*support),
       "NoScaleCheck":blend(factor*shape),"NoAngleCheck":blend(factor*amplitude),
       "Unscreened":blend(torch.ones_like(shape))}
    return z,torch.stack((used,shape,amplitude,support,value.expand_as(shape),
         adverse.expand_as(shape),raw.expand_as(shape),distance),-1)


def evaluate(bank,x,y,a,b,full=True):
    q=bank.query(x)
    proposed,h,w=held(bank,q,y,a,b)
    tests=shift(bank.x,x)
    pred,extra=apply_rule(h,y,a,b,proposed,tests)
    if not full:return {PRIMARY:pred[PRIMARY]}
    oldpred,_=old.evaluate(bank,x,y,a,b)
    torch.testing.assert_close(proposed,oldpred["Average"])
    pred.update(oldpred)
    wrong=y.roll(16,1)
    confused,check,_=held(bank,q,wrong,a,b)
    pred["BrokenPairs"]=apply_rule(check,wrong,a,b,confused,tests)[0][PRIMARY]
    game=games.fit(bank.x,y,bank.plan,x[...,:27])
    robust,plain=games.predict(game,x,bank.plan)
    pred.update(WorstMap=robust,MeanMap=plain)
    hi=game["upper"]
    lo=game["lower"]
    prob=(game["null"]-hi)/game["null"].clamp_min(TINY)
    more=torch.stack((hi-lo,lo,hi,prob,w[:,1:2].expand_as(lo)),2)
    assert set(pred)==set(METHODS)-set(OTHERS)-set(old.OTHERS)
    return pred,torch.cat((extra,more),2)

def crossfit(plan,x,y,anchor):
    """Two spatial folds with a separate temporal selection inside each.

    Training rows in the inner four folds are all on the opposite side.
    No query measurements enter this design-time calculation.
    """
    a,t,v=map(split_half,(x,y,anchor))
    flip=lambda z:z.reshape(-1,2,*z.shape[1:]).flip(1).reshape_as(z)
    u,w,b=map(flip,(a,t,v))
    bank=Bank(u,plan,geometry=False)
    q=bank.query(a)
    _,h,allp,_=forms(bank,q,w,b,v,mode="Inner")
    coeff=weights(h,w,mode="Inner",robust=False)[0]
    transfer=mix(coeff,allp)
    # Optimize the temporal criterion inside the training side. No side
    # fold is possible there. Keep the same penalty on movement.
    d=center(mix(coeff,h["Time"])-b)
    ref=center(w-b)
    steps=w.new_tensor([j/8. for j in range(9)])
    risk=size(ref[:,:,None,:]-steps[:,None]*d[:,:,None,:])
    mean=size(center(w)).mean(1,True).clamp_min(TINY)
    benefits=(risk[:,:,:1]-risk).unflatten(1,(4,4)).mean(2)/mean[:,None]
    value=.82*benefits.mean(1)+.18*benefits.amin(1)-.002*steps.square()
    level=steps[value.argmax(1,True)]
    angle,amplitude,_=shift(u,a)
    fitted=unsplit(v+(level*angle*amplitude)[...,None]*center(transfer-v))
    return size(center(y-fitted)),size(center(y-anchor))


def design(loss,target,past,pilot,source):
    w,_=local(past,pilot)
    angle,amp,_=shift(past,pilot)
    support=(angle*amp).unsqueeze(-1)
    benefit=size(center(target))[:,:,None]-loss
    # Regret relative to the mean of all six purchases. A shared
    # normalization applies to all layouts of one historical example.
    def contrast(z):
        v=z-z.mean(-1,True)
        width=z.amax(-1,True)-z.amin(-1,True)
        return v,width
    effect,mass=contrast(benefit)
    left=split_half(effect).view(len(loss),2,16,6)
    groups=left.unflatten(2,(2,8)).mean(3).flatten(1,2)
    scale=(w@mass).clamp_min(TINY)
    nominal=(w@effect)/scale
    adverse=groups.amin(1,True)/mass.mean(1,True).clamp_min(TINY)
    adverse=adverse.clamp(-1.,1.)
    utility=.82*nominal+.18*adverse
    # In pilot regions not represented by any agreement between two
    # spatial sides use the source-only conditional utility.
    a,b=left.mean(2).unbind(1)
    ab=(a*b).sum(-1)
    norm=(a.square().sum(-1)*b.square().sum(-1)).sqrt()
    confidence=((ab/norm.clamp_min(1.e-48)+1.)*.5).clamp(0.,1.)[:,None,None]
    prior=contrast(source)[0]
    weight=.85*support*confidence*(scale>TINY).double()
    def fuse(what,ratio):return ratio*what+(1.-ratio)*prior
    combined=fuse(utility,weight)
    shuffled=(w@effect.roll(16,1))/(w@mass.roll(16,1)).clamp_min(TINY)
    fixed=effect.mean(1,True).expand_as(combined)
    candidates=(combined,utility,fuse(utility,.85*confidence),fuse(nominal,weight),
        fuse(adverse,weight),fuse(utility,.85*support),fixed,fuse(shuffled,weight))
    return candidates,(w@benefit)


def decide(x,y,anchors,pilot,plans,source):
    assert x.shape[1:]==(32,6,75) and y.shape[1:]==(32,16)
    assert pilot.shape[-1]==27 and source.shape==(*pilot.shape[:-1],6)
    assert anchors.shape==(*x.shape[:-1],16)
    prior,_,_=old.decide(x,y,anchors,pilot,plans)
    loss,_=[torch.stack(t,2)for t in zip(*[
           crossfit(plans[j],x[:,:,j],y,anchors[:,:,j])for j in range(6)])]
    values,gain=design(loss,y,x[:,:,0,:27],pilot,source)
    hi,lo,worst,base,zero=games.decision(x,y,pilot,plans)
    scores=(*values,-lo,-base,-hi)
    assert len(scores)==len(DESIGNS)
    actions=torch.stack([z.argmax(-1)for z in scores],-1)
    return torch.cat((actions,prior),-1),gain,-scores[0]
