"""H326. Recover only components with credible transfer to the center.

Estimate a correction to a profiled law by the support it receives
from separated exterior shells. Combine a conditional physics basis
with generic response functionals. Every decision uses one history
and one packet. Test constancy under a query permutation separately.
"""
from pathlib import Path
import numpy as np,sys,torch
from . import transfer324 as s
from .registry import ar,save,table
from .report69 import archive
u,p,m,t,b,e,a,D=s.u,s.p,s.m,s.t,s.b,s.e,s.a,s.D
C=t.center
v=u.vector
STAGE="shield326a"
JOBS=u.JOBS
SOURCE="5eb8a1d358de7ce2fd9fbabb1d0acd288dd58a0e62f4ac7dc13f3306c57b8291"
SUPPORT=("Base","Rounded","Hindcast","Sine","Small","Late","Ensemble","LateRisk","Fixed","Corrected",
         "Guard","Visible","Overlap","Attenuate","Automatic","NoScreen","Patch","Estimated","Band","Ratio",
         "Adaptive","Worst","Stable","Safe","Risk","Mean","HistoryOnly","Shared","Split","Centered","Query")
FIELDS=("shape","raw","deep","wall","held","relative","gain","rawGain","move","variance","activity","risk","amplitude","coherence","fraction")
MODES=SUPPORT
FOLDS=4

def choose(data,allow,law):
    scale,x,q,dist,P,Y,mat,va,fn,osc,fa,fb=data
    n=len(scale)
    z=dist[388:421]
    ok=z>1.e-6
    good=z>=z[ok].quantile(.55)
    peak=z>=z[ok].quantile(.73)
    # All selectors see the same clock. Keep a minimum of three sites.
    hit=allow&good
    deep=allow&peak
    if int(deep.sum())<3:deep=hit
    assert int(hit.sum())>=3
    age=m.l.estimate(q,P[...,0],z,allow).argmin(2)
    packet=t.unroll(P,age)
    inc=packet[...,42:,:]-packet[...,9:42,:]
    ext=s.forecast(inc,mat)
    obs=q[...,42:]-q[...,9:42]
    eye=torch.eye(len(u.FIXED),device=q.device,dtype=D)
    I=eye[None,None].expand(n,2,-1,-1)
    ref=lambda a:I[:,:,u.FIXED.index(a)]
    bare=ref("Bare")
    decimal=ref("Decimal")
    W=ref("Stack")
    lowest=ref("Frequency")
    g=u.selector(obs,x,ext,va,fn,hit)
    j=u.selector(obs,x,ext,va,fn,deep)
    R=lambda tag:g[:,:,u.SELECTION.index(tag)]
    L=lambda tag:j[:,:,u.SELECTION.index(tag)]
    # Score energy ratios individually. History plus late packet evidence
    # prevents any single small-denominator alignment from setting the scale.
    def score(mask,method=ext):
        T=method[...,mask]
        response=obs[:,:,None,mask]
        nominal=response-ext[:,:,:1,mask]
        move=T-ext[:,:,:1,mask]
        rhs=response-T
        err=v(C(rhs))/v(C(nominal))
        full=v(rhs)/v(nominal)
        m=v(C(move))/v(C(nominal))
        proj=(C(move)*C(nominal)).sum(-1)/v(C(nominal)).square()
        return err,full,m,proj
    a0,raw,m0,p0=score(deep)
    b0,allscore,m1,p1=score(hit)
    history=.4*fa+.3*va+.3*fn
    hist=history[:,None].expand_as(a0)
    energy=.55*a0+.20*raw+.25*hist
    baseq=.5*b0+.20*allscore+.30*hist
    ste=(fa-fb).abs()[:,None]
    err0=obs[:, :, None,deep]-ext[:,:,:1,deep]
    err1=obs[:, :, None,hit]-ext[:,:,:1,hit]
    rel=v(C(err0))/v(C(err1))
    # Change of residual energy across shells, using a robust gate at
    # the data-consistency scale of the closest available sites.
    cohere=(rel*(int(hit.sum())/int(deep.sum()))**.5).clamp(0.,1.)
    step=v(C(err0))/v(C(obs[:,:,None,deep]))
    noise_floor=1.5e-7*(v(q[:,:,None,42:][...,deep])+v(q[:,:,None,9:42][...,deep]))
    significant=(v(err0)/(v(err0)+noise_floor)).square()
    histfit=(hist.clamp_min(.01).log()).clamp(-2.,2.)
    fallback=torch.softmax(-24.*(energy+.06*ste),-1)
    soft=torch.softmax(-20.*(.85*energy+.15*baseq),-1)
    mag=(m0.square()+.15*m1.square()+.10*ste.square()).clamp_min(1.e-16)
    amt=((p0+.15*p1)/mag).clamp(0.,1.)
    sub=2.*(p0+.15*p1)*amt-mag*amt.square()
    def refine(u):
        c=u*amt
        return c+(1.-c.sum(-1,True))*bare
    proj=refine(torch.softmax(11.*(sub-.25*histfit-.04*m0*amt),-1))
    root=refine(soft)
    episode=torch.sigmoid(10.*(osc-.62))[:,None,None]
    average=.5*L("Soft")+.5*L("Marginal")
    delta=.6*W+.25*lowest+.15*ref("Model")
    stack=.5*W+.5*lowest
    wave=.65*R("Marginal")+.35*ref("Whiten")
    bd=.55*W+.30*lowest+.15*ref("Model")
    band=episode*wave+(1.-episode)*bd
    top=.5*proj+.5*average
    # Pointwise screen after averaging. A decimal solver can be harmful
    # when it only approximately matches an estimated continuous scale.
    def test(candidate):
        value=candidate[:,:,None]@ext
        loss,raw,mag,p=score(deep,value)
        L,R,M,P=score(hit,value)
        hd=(candidate*hist).sum(-1,True)
        return .6*loss+.25*raw+.15*hd,.55*L+.25*R+.2*hd,mag,p
    def screen(candidate):
        loss,full,mag,p=test(candidate)
        ok=(loss<1.04)&(full<1.12)
        return torch.where(ok,candidate,top)
    # Conditional stationarity: high-frequency residuals that lose most
    # energy away from the boundary cannot justify a deep bulk correction.
    edge=episode*(1.-cohere).square()
    small=screen(delta)
    fast=screen(decimal)
    gate=significant*torch.sigmoid(14.*(.96-test(delta)[0]))
    anchor=gate*delta+(1.-gate)*top
    quiet=.5*fast+.5*screen(lowest)
    smooth=screen(stack)
    state=episode*quiet+(1.-episode)*small
    stable=cohere*top+(1.-cohere)*state
    guard=edge*screen(decimal)+(1.-edge)*top
    vis=significant*(1.-edge)
    transfer=vis*proj+(1.-vis)*bare
    ratio=(test(bd)[0]**2).clamp(0.,1.)
    # When external evidence overwhelmingly favors a single hypothesis
    # retain it. Otherwise profile all admissible perturbations.
    mask=(energy.amin(-1,True)<.5)
    alt=torch.where(mask,soft,stable)
    bulk=.65*average+.35*proj
    local=(1.-cohere)*screen(decimal)+cohere*bulk
    fine=episode*local+(1.-episode)*screen(bd)
    align=torch.softmax(-18.*(torch.maximum(a0,b0)+.2*hist),-1)
    if law==1:fixed=decimal
    else:fixed=stack
    cases=[bare,decimal,W,lowest,bd,R("Marginal"),R("Soft"),L("Soft"),fixed,top,
           guard,transfer,root,edge*quiet+(1.-edge)*average,alt,band,stable,anchor,fine,
           ratio*top+(1.-ratio)*bd,screen(state),align,screen(smooth),screen(quiet),
           soft,fallback,torch.softmax(-25.*hist,-1),.5*proj+.5*soft,
           torch.where(cohere<.5,small,proj),proj,average]
    assert len(cases)==len(SUPPORT)
    out=torch.stack(cases,2)
    assert ((out.sum(-1)-1.).abs()<1.e-8).all()
    selected=t.unroll(Y,age)
    center=s.forecast(selected,mat)
    core=out@center
    clock=m.l.estimate(q,P[...,0],z,allow)
    # Empirical spread and nominal residual at the nearest sites are
    # diagnostics of uncertainty. They are not deterministic upper bounds.
    d0=C(core)
    d1=C(center)
    variance=((out@d1.square().sum(-1,True)).squeeze(-1)-d0.square().sum(-1)).clamp_min(0.).sqrt()
    risk=variance/v(d0)+step
    margin=clock.sort(-1).values
    gap=margin[:,:,1]-margin[:,:,0]
    return out@ext,core,age,variance,risk,cohere,step,significant,gap


def predict(h,q,k,mesh,state,rule,law,c,base,d,valid,audit=False):
    data=s.prepare(h,q,k,mesh,c,state,rule,law,base,d,valid)
    scale,x,Q,dist=data[:4]
    z=dist[388:421]
    use=z>1.e-6
    good=z>=z[use].quantile(.55)
    peak=z>=z[use].quantile(.73)
    rank=z.argsort(descending=True).argsort()
    ref=x.new_zeros(len(x),2,len(MODES),33)
    clocks=[]
    for fold in range(FOLDS):
        mask=(rank%FOLDS!=fold)&use
        est,_,age,*_=choose(data,mask,law)
        ref[...,~mask]=est[...,~mask]
        clocks.append(age+13)
    deep=choose(data,use&~peak,law)[0]
    _,core,age,var,risk,cohere,step,sig,gap=choose(data,use,law)
    if audit:
        for j in (0,1):
            other=Q.flip(1).clone()
            other[:,j]*=3.
            copy=(*data[:2],other,*data[3:])
            _,alt,clock,*_=choose(copy,use,law)
            torch.testing.assert_close(alt[:,1-j],core[:,j],atol=1.e-12,rtol=1.e-11)
            assert torch.equal(clock[:,1-j],age[:,j])
    clocks.append(age+13)
    target=Q[:,:,None,42:]-Q[:,:,None,9:42]
    def score(a,mask):
        return v(C(a[...,mask]-target[...,mask]))/v(C(target[...,mask]))
    sh=score(ref,good)
    raw=v((ref-target)[...,good])/v(target[...,good])
    ratio=sh/sh[:,:,:1].clamp_min(1.e-20)
    move=v(C(core-core[:,:,:1]))/v(C(core[:,:,:1]))
    vals=(sh,raw,score(deep,peak),score(ref,good&~peak),score(ref,peak),ratio,
          (ratio<1.-1.e-8).double(),(raw<raw[:,:,:1]*(1.-1.e-8)).double(),move,
          var*scale[:,None,None],data[9][:,None,None],risk,step,cohere,sig)
    return core*scale[:,None,None,None],torch.stack([f.expand_as(sh)for f in vals],3),torch.stack(clocks,2)


@torch.no_grad()
def run(root,home,i):
    k,version=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,ref,c,info,raw=e.read(home,i%2)
    aux=b.data(home,i%2,("aux",))[0]
    mesh=[ref]+[a.load(home,k,m,e.SOURCE)for m in ("partial","graph")]
    base,defects,valid=u.read(home,i%2)
    start=a.m.tick()
    state,choice=t.profile(aux,version)
    values=[];indices=[]
    for law in (0,1):
        for rule in t.RULES:
            sel=torch.where((state[:,1]==law)&(choice//4==p.RULES.index(rule)))[0]
            if not len(sel):continue
            for jx,ix in enumerate(sel.split(32)):
                val=predict(h[ix],q[ix],k,mesh,state[ix],rule,law,c[ix],base[ix],defects[ix],valid[ix],audit=jx==0)
                assert all(v.isfinite().all()for v in val)
                values.append(val)
                indices.append(ix)
            print(i,law,rule,len(sel),round(a.m.tick()-start,2),flush=True)
    seq=torch.cat(indices)
    assert len(seq)==len(seq.unique())==len(h)
    order=seq.argsort()
    out={k:torch.cat(v,0)[order].cpu().numpy()for k,v in zip(("pred","metrics","clock"),zip(*values))}
    elapsed=a.m.tick()-start
    rows=[]
    for j,mode in enumerate(MODES):
        obj=out["metrics"][:,:,j].reshape(-1,len(FIELDS))
        rows.append(dict(domain=k,version=version,mode=mode,exact=float((out["clock"][:,:,4]==np.array([13,14])).mean()),clockcv=float((out["clock"][:,:,:4]==np.array([13,14])[None,:,None]).mean()),closer=float((obj[:,5]<1.-1.e-8).mean()),movement=float((obj[:,8]>1.e-10).mean()),
              **dict(zip(FIELDS,np.median(obj,0).tolist()))))
    f=root/f"{i}.npz"
    sha=save(f,choice=choice.cpu().numpy(),**out)
    ar.put(f.with_suffix(".json"),dict(rows=rows,seconds=elapsed,source=SOURCE,sha=sha,domain=k,version=version))
    print("end",i,flush=True)


def seal(root,home):
    files={};rows=[];timing=[]
    for i in range(8):
        f=root/f"{i}.npz"
        r=ar.get(f.with_suffix(".json"))
        assert r["sha"]==ar.stamp(f)and r["source"]==SOURCE
        files[str(i)]=r["sha"]
        rows+=r.pop("rows");timing.append(r)
    for k in a.m.g.PANELS:
        for ver in t.HYPOS:
            arr=[t for t in rows if t["domain"]==k and t["version"]==ver]
            best=min(arr,key=lambda r:r["shape"])
            print(k,ver,best["mode"],min(arr,key=lambda r:r["deep"])["mode"],*(round(x["shape"],9)for x in (arr[0],arr[5],arr[14],arr[18],arr[-4],best)),arr[0]["exact"],arr[0]["clockcv"],round(arr[14]["deep"],8),round(arr[0]["deep"],8))
    table(root/"report.csv",rows)
    table(root/"times.csv",timing)
    ar.put(root/"sealed.json",dict(files=files,source=SOURCE,modes=MODES,metrics=FIELDS,versions=t.HYPOS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["report.csv","times.csv","sealed.json"],"pack326_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
