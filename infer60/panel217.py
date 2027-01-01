"""Conditional decision features. No collection or ordinal is an input."""
import torch
from . import dev212 as d
from .design80 import rms,ctr
from .network80 import keys
import torch.nn.functional as F

# One row per predicted increment. Paired outputs with different assimilation
# strengths measure sensitivity to current readings.
TYPES=("Transfer","Shift","Joint","Base","Coarse","Fine","Resolve","Iso","IsoWide","Linear","Drift","Short","Prior","Spatial","Adaptive","Still")
M=len(TYPES)
Z=15
K=13
LEG=12
D=torch.double
LOGLO=-18.


def panel(q,x):
    # All scale factors are per request.
    q=q.double()
    i,j=keys(14,q.device)[-2:]
    delta=q[:,:,j]-q[:,:,i]
    prev=q[:,:,i[:9]]-q[:,:,:9]
    scale=rms(delta).clamp_min(1.e-8)
    mag=rms(ctr(delta)).clamp_min(1.e-8)
    state=rms(ctr(.5*(q[:,:,i]+q[:,:,j]))).clamp_min(1.e-7)
    log=lambda z:z.abs().clamp_min(1.e-9).log().clamp(LOGLO,9.)
    rows=[]
    values=[]
    ok=[]
    def add(name,label,v,cv,hold,prior,risk,alt,fits,cl,age,features):
        assert label==TYPES[len(rows)]
        x0=rms(ctr(v))
        v=ctr(v)*(.90*scale/x0).clamp_max(1.)[...,None]+v.mean(-1,True).clamp(-4.*scale[...,None],4.*scale[...,None])
        cost=log(cv)
        assert len(features)==5
        n=torch.stack([cost,log(hold),log(prior),log(risk),log(x0/scale),log(rms(ctr(alt-v))/scale),
                       log(fits),(cl-1.5)*1.5,(age-14.)*.8,*features],-1)
        rows.append(n)
        values.append(v)
        ok.append(x[name]["valid"][:,None].expand_as(scale))
    u=x["nonlinear"]
    g=lambda k:u["info"][...,d.u.INFO.index(k)]
    r=lambda k:u["pred"][:,:,d.u.VIEW.index(k)]
    sw=g("choose")>.5
    mm=g("mismatch")
    risk=g("risk")/scale
    zero=scale*0.
    group=lambda v:torch.where(sw,v,zero)
    flag=group(g("motion_prob"))
    for label,y,t in (("Transfer","Moving","Same"),("Shift","Velocity","Moved"),("Joint","Same","Sharp")):
        change=sw if label=="Transfer"else torch.full_like(sw,label=="Shift")
        take=lambda k,v:torch.where(change,g(k),v)
        add("nonlinear",label,r(y),take("new_error",mm),g("held"),mm,risk,r(t),g("gain"),zero+1.5,
            take("new_age",g("age")),[log(g("new_error")),log(g("hold_move")),log(g("from_error")),
                                        (flag-.5)*3.,log(g("inflation"))])
    for name,label,y,t in (("base","Base","PRESS","Current"),("base","Coarse","Current","Tight"),
                          ("fine","Fine","PRESS","Current"),("fine","Resolve","Current","Tight")):
        g=lambda k:x[name]["info"][...,d.w.INFO.index(k)]
        r=lambda k:x[name]["pred"][:,:,d.w.VIEW.index(k)]
        add(name,label,r(y),g("cv"),g("hold"),g("prior"),g("uncert"),r(t),g("fit"),g("family"),
            g("age"),[log(g("cv_pair")),log(g("cv_level")),log(g("energy")/scale),log(g("error")),log(g("move")/scale)])
    for label,c,y in (("Iso",3,"Current"),("IsoWide",4,"Current"),("Linear",1,"Current"),("Drift",1,"Late"),("Short",0,"Late")):
        g=lambda k:x["analytic"]["info"][:,:,c,d.l.INFO.index(k)]
        r=lambda k:x["analytic"]["pred"][:,:,c*len(d.l.VIEW)+d.l.VIEW.index(k)]
        add("analytic",label,r(y),g("cv"),g("late"),g("symbol"),g("radius")/scale,
            r("Power" if y=="Current" else "Current"),g("fit"),zero,g("age"),
            [log(g("pair")),log(g("level")),log(g("align")/scale),log(g("evidence")),log(g("pilot"))])
    if "frozen"in x:
        t=x["frozen"]
        def cost(z):return z[...,1]+z[...,2]+.25*(z[...,3]+z[...,4])
        b=t["wide"]
        a=t["narrow"]
        g=lambda k:torch.where(cost(b)<cost(a),b[...,k],a[...,k])
        y=t["pred"][:,:,0]
        mismatch=torch.minimum(cost(b),cost(a))
        add("frozen","Prior",y,mismatch,g(1),g(3),g(18)/scale,t["pred"][:,:,2],
            g(6),g(0),g(5),[log(g(2)),log(g(4)),log(g(16)),log(g(17)),log(g(21))])
    else:
        rows.append(torch.zeros_like(rows[0]))
        values.append(torch.zeros_like(values[0]))
        ok.append(torch.zeros_like(ok[0]))
    g=lambda k:x["kernel"]["info"][...,d.k.INFO.index(k)]
    r=lambda k:x["kernel"]["pred"][:,:,d.k.VIEW.index(k)]
    for label,y,t in (("Spatial","Flat","Soft"),("Adaptive","Adaptive","Median"),("Still","Flat","Adaptive")):
        v=r(y) if label!="Still"else r(y)*0.
        add("kernel",label,v,g("holdout"),g("min"),1.-g("confidence"),g("risk"),r(t),g("gap"),
            zero+1.5,zero+14.,[log(g("length")),log(g("noise")),log(g("transfer")/scale),log(g("support")),g("coherence")*2.])
    ok[Z]=torch.ones_like(ok[0])
    extra=torch.stack([log(scale/state),log(mag/scale),log(rms(prev)/scale),log(rms(delta[...,:9]-prev)/scale),
                       log(g("risk")),log(g("length")),log(g("holdout")),log(g("noise")),
                       log(g("transfer")/scale),log(1.-g("confidence")),2.*g("coherence"),g("exponent")],-1)
    u=torch.stack(rows,2)
    y=torch.stack(values,2)
    valid=torch.stack(ok,2)
    assert y.isfinite().all()and u.isfinite().all()and extra.isfinite().all()
    return u,y,valid,scale,extra


def flatten(t):
    return tuple(v.flatten(0,1) for v in t)


def geometry(data,omit=False):
    u,y,valid,s,extra=data
    # Disagreement in the target geometry, measured in observable units.
    z=ctr(y)/s[...,None,None]
    valid=valid.clone()
    if omit:valid[:,LEG]=False
    dist=rms(z[:,:,None,:]-z[:,None,:,:])
    d=dist.masked_fill(~valid[:,None],float("inf"))
    small=d.sort(-1).values[:,:,[1,3,6]]
    # Distinct model groups. Variants at a single width are not independent votes.
    pools=((0,1,2),(3,4,5,6),(7,8,9,10,11),(12,),(13,14),(15,))
    peer=torch.stack([d[:,:,idx].amin(2)for idx in pools],-1)
    proximity=torch.cat((small,peer),-1).clamp(1.e-8,2.).log().clamp(-15.,1.)
    family=torch.eye(M,device=y.device,dtype=y.dtype)[None].expand(len(y),-1,-1)
    raw=torch.cat([u,proximity,extra[:,None,:].expand(-1,M,-1)],-1)
    # A fixed coordinate transform does not use batch statistics.
    x=torch.cat([raw.clamp(-18.,10.)/4.,family],-1)
    x=x.masked_fill(~valid[...,None],0.)
    return x.float(),z.float(),valid,dist.float()


def evidence(data,valid):
    u,y,_,s,x=data
    clip=lambda z:z.clamp_min(1.e-8)
    v=u[...,:7].exp()
    cv,hold,prior,risk,energy,adjust,fit=v.unbind(-1)
    elig=valid.clone()
    # Different diagnostic units across families. Prefer a small held-out
    # error over the propagated local covariance if misspecification is likely.
    measure=cv+.4*hold+.04*prior+.4*risk
    measure[:,:3]=cv[:,:3]+.15*hold[:,:3]
    measure[:,1]=cv[:,1]*1.15+.25*hold[:,1]+.10*u[:,1,10].exp()
    measure[:,2]*=1.1
    measure[:,3:7]=cv[:,3:7]+.08*prior[:,3:7]+.35*risk[:,3:7]+.25*hold[:,3:7]
    measure[:,[4,6]]*=1.2
    measure[:,7:12]=cv[:,7:12]+.035*prior[:,7:12]+.3*risk[:,7:12]+.8*hold[:,7:12]
    measure[:,LEG]=cv[:,LEG]*.75
    measure[:,K]=.18*x[:,4].exp()+.12*x[:,6].exp()+.001
    measure[:,K+1]=1.25*measure[:,K]
    measure[:,Z]=.3
    measure=clip(measure).masked_fill(~elig,1.e10)
    return measure.log().float()


def dataset(home,corrected=False):
    rows=[]
    for j,p,q,x,y in d.gather(home):
        if corrected:
            from . import predict215 as sol
            for branch in sol.KINDS:
                files=[sol.path(home/sol.ROOT,"dev"+str(j),i,branch) for i in range(8)]
                parts=[d.ar.load(f,d.ar.get(f.with_suffix(".json"))["sha"]) for f in files]
                x[branch]={}
                for key in parts[0]:
                    dest=parts[0][key]
                    value=d.np.empty((len(q),*dest.shape[1:]),dtype=dest.dtype)
                    for i,a in enumerate(parts):value[i::8]=a[key]
                    x[branch][key]=torch.as_tensor(value,device=q.device)
        # The two incompatible futures are a test of ambiguity, never training data.
        if j==7:continue
        block=flatten(panel(q,x))
        assert y.ndim==3
        rows.append((*block,y.flatten(0,1).double(),torch.full((q.numel()//75,),j,device=q.device)))
    a=tuple(torch.cat(v)for v in zip(*rows))
    assert len(a[0])==2816
    return a[:5],a[5],a[6]


def features(dat):
    x,z,m,dist=geometry(dat)
    plain=evidence(dat,m)
    target_scale=dat[3]
    return x,z,m,dist,plain,target_scale
