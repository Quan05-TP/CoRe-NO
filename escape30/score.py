"""H30 sealed evaluation. NumPy only and no fitting, on the storage host."""
from pathlib import Path
import json
import numpy as np
from . import plan as A, audit
from continuum25 import geometry as G, reliability as C, resampling as B
I,H,R,P=A.I,A.H,A.R,A.P
S=len(P.SEEDS)
HOLD=A.ARMS.index("Hold")
NAME=A.PRIMARY+".raw"
DIRECT=A.ADDED[len(A.NEW):]
PRIOR=DIRECT+("Escape.NoNet",)
CONVENTIONS=("native","offset","scaled")
MACROS={"systems":(0.,0.,0.,1./3,1./6,1./6,1./6,1./6),
        "inference":(0.,0.,0.,.5,.25,.25,0.,0.),
        "recurring":(1./3,1./3,1./3,0.,0.,0.,0.,0.)}
COMPONENTS=("constant","low","middle","high","spatial","joint")
PANELS=tuple(A.GROUPS)+tuple(MACROS)
READERS=("chance","source","half","shade","centralHead")
CONTROLS=A.OPTIONS
MEANS=A.COMPARATORS

TAGS=("network","wave","flow","periodic")
TABLES=("risk","comparisons","seeds","envelopes","decision","units","paths",
        "modes","regions","calibration","retained","mechanism","alternative",
        "raw_confidence","adjusted_confidence","alignment","strip","routes",
        "oracle","diagnostic","groups","frontier","unitsensitivity","ablate","view",
        "contamination","subgroups","gaps","influence")
FILES=tuple(k+".csv" for k in TABLES)
# Shared RNG seeds by source. Singletons below receive case weight one.
STREAMS=("Wave-Layer","Wave-Gauss","strata","bumps","Collision","plume","plume","plume")
assert S==8 and len(A.ARMS)==616 and NAME==A.ARMS[0] and HOLD==610
assert len(MEANS)==90 and len(DIRECT)==22 and len(A.METHODS)==261
assert tuple("Escape."+k for k in A.BASELINES)==DIRECT
PRIMARY_PANELS=("Devito","Mantle1","Mantle2","AFiD","Cube","systems","inference")


def groups():
    def ids(keys):
        return [A.ARMS.index(k) for k in keys]
    def both(keys):
        return ids(tuple(k+"."+v for k in keys for v in R.VERSIONS))
    controls=both(PRIOR)
    bare=ids([k+".network"for k in DIRECT])
    same=controls+bare
    past=both(A.Z.METHODS)+ids(A.Z.BARE)
    pools=dict(current=same+past+ids(R.REF),matched=same,prior=controls,network=bare,
               direct=both(DIRECT),directRaw=ids([k+".raw"for k in DIRECT]),
               previous=past,classical=ids(R.REF),all=list(range(1,len(A.ARMS))))
    for values in pools.values():
        assert len(values)==len(set(values)) and min(values)>0
    return pools


def units(panel):
    """Map windows to independent data units, with the same labels across views."""
    g=np.arange(A.N)[A.GROUPS[panel]]
    j=np.searchsorted(np.cumsum(A.LENGTHS),g[0],side="right")
    k=A.PANELS[j]
    it=g-A.CUT[k].start
    assert it.min()>=0 and it.max()<A.LENGTHS[j]
    if k=="Devito":
        uid=it//8
    elif k in ("Mantle1","Mantle2"):
        uid=it//9
    elif k in ("AFiD","Cube"):
        uid=np.zeros(len(it),int)
    else:
        uid=it
    return STREAMS[j],uid


def boot(x,panel,draws):
    z=x[:,A.GROUPS[panel]]
    assert z.shape[0]==S
    stream,u=units(panel)
    # Preserve case weights within unequal clusters. The upstream stream
    # keys select RNG seeds only and never source labels or source data.
    group=np.unique(u,return_inverse=True)[1].ravel()
    v=B.distribution(z.reshape(*z.shape[:2],-1),stream,group,draws)
    return v.reshape((len(v),)+z.shape[2:])


CONTRASTS={
    "Devito":(("band",(.5,.5,-.5,-.5)),("width",(-.5,.5,-.5,.5)),
              ("interaction",(-1.,1.,1.,-1.))),
    "Cube":(("plane",(-1.,1.)),),
    "AFiD":(("stride",(-1.,0.,1.)),)}
STRATA={"Devito":("HighSmall","HighLarge","LowSmall","LowLarge"),
        "Cube":("XZ","XY"),"AFiD":("Step1","Step2","Step3")}
for panel in ("Mantle1","Mantle2"):
    STRATA[panel]=("Step05","Step10","Step15","Age0","Age1","Age2")
    CONTRASTS[panel]=(("stride",(-1.,0.,1.,0.,0.,0.)),
                      ("age",(0.,0.,0.,-1.,0.,1.)))
PAIRWISE=("Trace","TraceJ0","FullAKR","Hold","Strong.SymWide.raw","Transfer.Anchor.raw",
          "Inverse.Wave.raw","Inverse.NoLearn.raw","Inverse.NoEmpirical.raw",
          "Escape.DynamicCouple.network","Escape.SymWide.raw","Escape.NoNet.raw",
          "Escape.Before.raw","Escape.Ray.raw","Escape.Reverse.raw","Escape.NoJoint.raw",
          "Escape.Symmetry.raw","Escape.NoDrift.raw","Escape.NoTrust.raw","Escape.Bands.raw")


def paired_views(rows,budget,panels):
    # Slices and views retain the same underlying case draws.
    # Positive = more advantage on the positive side of this contrast.
    # This is about changes in normalized skill, not two absolute RMSEs.
    pools=groups()
    for k,contrasts in CONTRASTS.items():
        columns=[panels[k+s]for s in STRATA[k]]
        _,u=units(k)
        for suf in STRATA[k]:
            assert np.array_equal(np.unique(units(k+suf)[1]),np.unique(u))
        for rival in (*PAIRWISE,"matched","current"):
            def contrast(v):
                best=v[:,pools[rival]].min(1) if rival in pools else v[:,A.ARMS.index(rival)]
                return (best-v[:,0])*100.
            v=np.stack([contrast(col)for col in columns])
            for name,weights in contrasts:
                a=np.asarray(weights)@v
                lo,hi=B.interval(a)
                rows["view"].append(dict(clock=budget,panel=k,measure=name,rival=rival,
                    difference=a[0],lo=lo,hi=hi,positive=int(np.sum(a[1:B.START]>0.)),
                    lower=a[1:B.START].min(),upper=a[1:B.START].max()))


def aggregate(risk,weights):
    out=sum(w*risk[k] for k,w in zip(A.PANELS,weights))
    assert abs(sum(weights)-1.)<1.e-12
    return out


def field(rows,clock,encoding,err,draws):
    pools=groups()
    assert err.shape==(S,A.N,len(A.ARMS))
    assert np.isfinite(err).all() and err.min()>=0.
    assert np.array_equal(err[:,:,HOLD:],np.broadcast_to(err[:1,:,HOLD:],err[:,:,HOLD:].shape))
    scores={}
    for k in A.GROUPS:
        v=boot(err,k,draws)
        assert np.min(v[:,HOLD])>0.
        for j,arm in enumerate(A.ARMS):
            rows["risk"].append(dict(clock=clock,encoding=encoding,panel=k,rival=arm,
                rmse=v[0,j],hold=v[0,HOLD],pooledSkill=G.points(v[0,j],v[0,HOLD])))
        v/=v[:,HOLD:HOLD+1].copy()
        scores[k]=v
    for k,w in MACROS.items():
        scores[k]=aggregate(scores,w)
        scores[k][:,HOLD]=1.
    for k,x in scores.items():
        meta=dict(clock=clock,encoding=encoding,panel=k)
        left=x[:,0]
        for j,arm in enumerate(A.ARMS):
            rows["comparisons"].append(dict(**meta,rival=arm,**B.difference(left,x[:,j])))
            rows["seeds"].append(dict(**meta,rival=arm,risk=x[0,j],skill=G.points(x[0,j],1.),
                **{"r"+str(i):float(v)for i,v in enumerate(x[1:B.START,j])}))
        for key,idx in pools.items():
            v=x[:,idx]
            opponent=A.ARMS[idx[v[0].argmin()]]
            best=v.min(1)
            d=dict(**meta,group=key,rule="single",rival=opponent,**B.difference(left,best))
            rows["envelopes"].append(d)
            if k in MACROS:
                v={t:scores[t][:,idx] for t in A.PANELS}
                z=aggregate({t:r.min(1) for t,r in v.items()},MACROS[k])
                assert np.all(z<=best+1.e-10)
                which=" | ".join(A.ARMS[idx[r[0].argmin()]] if w>0 else "excluded"
                                 for r,w in zip(v.values(),MACROS[k]))
                d=dict(**meta,group=key,rule="perPanel",rival=which,**B.difference(left,z))
                rows["envelopes"].append(d)
            if k in A.PANELS+tuple(MACROS) and key in ("matched","prior","current","all"):
                rows["decision"].append(d.copy())
    if encoding=="native":
        paired_views(rows,clock,scores)
    return {k:scores[k] for k in A.PANELS}


def region_loss(predicted,y):
    e=predicted-y
    return np.sqrt(G.region_power(np.ascontiguousarray(e.reshape(-1,16)))).reshape(e.shape[:-1]+(5,))


def gain(v):
    lo,hi=B.interval(v)
    return dict(gain=v[0],lo=lo,hi=hi,wins=int(np.sum(v[1:B.START]>0.)),
                stable=int(lo>0. and np.all(v[1:B.START]>0.)))


def probability(rows,budget,prob,err,hold,draws):
    assert prob.shape==(S,A.N,5,len(READERS))
    assert np.isfinite(prob).all() and 0.<=prob.min()<=prob.max()<=1.
    brier=np.square(prob-(err<hold[None])[...,None])
    for panel,sl in A.GROUPS.items():
        risk=boot(brier,panel,draws)
        for j,k in enumerate(READERS):
            tag=dict(clock=budget,panel=panel,estimator=k)
            for i,region in enumerate(C.REGIONS):
                r=risk[:,i,j]
                rows["regions"].append(dict(**tag,region=region,brier=r[0],
                              anchor=risk[0,i,0],**gain(r-risk[:,i,0])))
            cases=[C.rankstats(prob[i,sl,0,j],err[i,sl,0],hold[sl,0]) for i in range(S)]
            v=C.average([z[0] for z in cases])
            assert abs(v[3]-risk[0,0,j])<1.e-12
            rows["calibration"].append(dict(**tag,windows=int(v[0]),event=v[1],
                probability=v[2],brier=v[3],ece=v[4],auc=v[5],ties=v[6],distinct=v[7],
                defined=int(sum(np.isfinite(z[0][5]) for z in cases))))
            for n,r in zip(C.CHECK,C.average([z[2] for z in cases])):
                rows["retained"].append(dict(**tag,coverage=n,event=r[0],
                    rmse=r[1],hold=r[2],skill=r[3]))


def basis():
    u=np.cos((np.arange(4)+.5)*np.arange(4)[:,None]*np.pi/4.)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    mat=np.kron(u,u)
    x,y=np.indices((4,4))
    tag=np.digitize((x*x+y*y).ravel(),[1,4,10])
    return mat,np.column_stack((np.eye(4)[tag],tag>0,np.ones(16)))


def bands(x):
    mat,groups=basis()
    w=x@mat.T
    return np.sqrt(np.maximum(np.square(w)@groups,0.)/groups.sum(0))


def alignment(u,v):
    e=lambda x:np.linalg.norm(x,axis=-1)
    return np.divide((u*v).sum(-1),e(u)*e(v),out=np.zeros(u.shape[:-1]),where=e(u)*e(v)>0.)


def mechanism(rows,budget,pred,d,y,draws,ev,obs,audit_info):
    # [seed, window, variant, cell], in native units.
    assert pred.shape==(S,A.N,len(MEANS),16) and d.shape==(S,A.N,80)
    assert np.isfinite(pred).all() and np.isfinite(d).all()
    mat,g=basis()
    p=pred[:,:,0]
    b=p@mat.T
    t=y@mat.T
    margin=((b*(t-b))@g)/g.sum(0)
    energy=(b*b)@g/g.sum(0)
    rel=(2.*margin+energy)
    # Check a signed identity for *each* spatial component, jointly
    # and separately. These are squared errors, not the primary loss.
    wanted=bands(y)[None]**2-bands(p-y)**2
    np.testing.assert_allclose(rel,wanted,atol=1.e-12,rtol=1.e-7)
    target=bands(y)
    norms=bands(pred-y[:,None])
    agree=alignment(pred,y[:,None])
    val=np.concatenate((norms,np.broadcast_to(target[:,None],(S,A.N,1,len(COMPONENTS)))),axis=2)
    for panel,sl in A.GROUPS.items():
        meta=dict(clock=budget,panel=panel)
        # Geometry in the native convention, independent components of the error.
        scores=boot(val,panel,draws)
        ref=scores[:,-1]
        for j,arm in enumerate(MEANS):
            rows["alignment"].append(dict(**meta,arm=arm,cosine=agree[:,sl,j].mean(),
                positive=(agree[:,sl,j]>0.).mean(),gain=G.ratio(
                    G.rms(pred[:,sl,j]).mean(),G.rms(y[sl]).mean())))
            for k,n in enumerate(COMPONENTS):
                a=scores[:,0,k]
                v=scores[:,j,k]
                rows["modes"].append(dict(**meta,arm=arm,band=n,rmse=v[0],
                    hold=ref[0,k],skill=G.points(v[0],ref[0,k]),
                    **gain(100.*G.ratio(v-a,ref[:,k]))))
        mass=d[:,sl,72:76]
        rows["paths"].append(dict(**meta,**{k:mass[...,j].mean()for j,k in enumerate(TAGS)},
            effective=(1./d[:,sl,65]).mean(),epsilon=d[:,sl,66].mean(),
            scarcity=d[:,sl,67].mean(),slope=d[:,sl,68].mean(),limit=d[:,sl,69].mean(),
            margin=d[:,sl,70].mean(),gap=d[:,sl,71].mean(),rate=d[:,sl,76].mean(),
            change=d[:,sl,77].mean(),persistence=d[:,sl,78].mean(),link=d[:,sl,79].mean()))
        for k,n in enumerate(COMPONENTS):
            u=margin[:,sl,k]
            rows["mechanism"].append(dict(**meta,band=n,negative=(u<0.).mean(),
                mean=u.mean(),squareDecrease=rel[:,sl,k].mean(),
                improved=(rel[:,sl,k]>0.).mean(),magnitude=energy[:,sl,k].mean()))
        for j,name in enumerate(("network","proposal","mean","local")):
            v=d[:,sl,j*16:(j+1)*16]
            rows["alternative"].append(dict(**meta,mean=name,
                risk=G.ratio(G.rms(v-y[sl]).mean(),G.rms(y[sl]).mean()),
                size=G.ratio(G.rms(v).mean(),G.rms(y[sl]).mean()),
                cosine=alignment(v,y[sl]).mean()))

    directions(rows,budget,pred,d,y,ev,obs,draws,audit_info)


def witness(v,y):
    # Compute geometric ceilings *after* reveal. No tuning, choosing or
    # scoring a rival by its ceiling. Proofs concern a nominal law only.
    ix=A.RESTORE[:A.N]
    frame=v["frame"][ix]
    a=v["step"][ix]
    d=v["detail"][ix]
    pred=v["deep"][ix].astype(float)
    ans=[]
    for start in range(0,A.N,128):
        s=slice(start,start+128)
        z=v["z"][ix[s]]
        w=v["w"][ix[s]]
        h=frame[s]
        rate=d[s,76]
        q=(h*y[s,None]).sum(2)
        resolved=(h*q[:,:,None]).sum(1)
        true=G.rms(y[s])
        floor=G.rms(y[s]-resolved)
        inside=G.rms(resolved-pred[s])
        delivered=G.rms(y[s]-pred[s])
        diff=np.abs(floor**2+inside**2-delivered**2)
        assert (diff<=3.e-6*(true**2+delivered**2)+1.e-18).all()
        action=a[s,None]
        baseline=np.linalg.norm(z,axis=2)
        after=np.linalg.norm(z-action,axis=2)
        priori=(w*baseline).sum(1)*rate/4.
        post=(w*after).sum(1)*rate/4.
        future=(w*(after<baseline)).sum(1)
        unresolved=(w*z[:,:,-1]).sum(1)*rate/4.
        # Potentially large mass on zero events is handled explicitly.
        spread=(w*(baseline==0.)).sum(1)
        acts=G.rms(pred[s])
        alpha=d[s,66]
        center=(1.-alpha)*(priori-post)-alpha*acts
        np.testing.assert_allclose(center,d[s,70]*rate/4.,atol=1.e-10,rtol=2.e-5)
        aperture=w[:,128:160].sum(1)
        pulse=w[:,160:].sum(1)
        entropy=-(w*np.log(w.clip(1.e-300,None))).sum(1)
        ans.append(np.column_stack([floor,inside,priori,post,future,unresolved,spread,
                       acts,center,entropy,aperture,pulse,(G.rms(h)>.125).sum(1)]))
    return np.vstack(ans)


DIAGNOSTICS=("nearest","concentration","distrust","scarcity","slope","maxMove","margin",
             "gap","rate","variation","lag","link","spatial","gradient","agreement",
             "gaussian","ricker","refined","snr","stratified","unobserved","aperture","pulse")
CANDIDATES=("hold","network","proposal","mean","local","initial","refined","column",
            "bridge","profile","primary","best_of_list")
FOCUS=A.FITTED[1:]


def partition(x,n=4):
    # Retain ties in original order. A quartile is descriptive when
    # its score is constant. No selection of a threshold by test loss.
    order=np.argsort(x,axis=1,kind="stable")
    for i,p in enumerate(np.array_split(order,n,axis=1)):
        yield i+1,(np.arange(S)[:,None],p)


def directions(rows,budget,pred,d,y,ev,obs,draws,audit_info):
    rate=d[:,:,76]
    epsilon=d[:,:,66]
    slope=d[:,:,68]
    possible=slope.clip(0.)/(1.+slope.clip(0.))
    limit=d[:,:,69]
    zero=G.rms(y)
    loss=G.rms(pred[:,:,0]-y)
    h=np.broadcast_to(zero,loss.shape)
    good=loss<h
    skill=h-loss
    floor,inside,prior,post,win,miss,atom,step,marg,ent,aperture,pulse,rank=audit_info.transpose(2,0,1)
    cap=d[:,:,71]*rate/4.
    eligible=possible>epsilon
    selected=step>1.e-7*rate
    # Compare the event implied by the law to held-out calibration,
    # both for a global decision and within each physical group.
    np.testing.assert_allclose(rate,ev[:,:,0],rtol=1.e-10)
    np.testing.assert_allclose(step,G.rms(pred[:,:,0]),rtol=1.e-12)
    np.testing.assert_allclose(marg,d[:,:,70]*rate/4.,atol=1.e-10,rtol=2.e-5)
    assert np.all(limit<=possible+4.e-6)
    assert np.all(rank<=9) and np.all((aperture+pulse)<=1.+1.e-10)
    candidate=[np.zeros_like(pred[:,:,0])]
    candidate.extend(d[:,:,i:i+16]for i in (0,16,32,48))
    candidate.extend(ev[:,:,i:i+16]for i in (52,68,84,100,116))
    candidate.append(pred[:,:,0])
    err=G.rms(np.stack(candidate,2)-y[:,None])
    best=err.min(2)
    truezero=h==0.
    assert err.shape[2]+1==len(CANDIDATES)
    choices=np.argmin(err,2)
    # A bound, conditional on being in the specified neighborhood.
    # A single negative outcome does not disprove a bound in expectation.
    with np.errstate(invalid="ignore",divide="ignore"):
        for k,sl in A.GROUPS.items():
            meta=dict(clock=budget,panel=k)
            avg=lambda v:float(v[:,sl].mean())
            tot=avg(h)
            div=lambda v:G.ratio(avg(v),tot)
            skill0=100.*(1.-div(loss))
            def gainpoints(x):return 100.*div(x)
            row=dict(**meta,windows=len(y[sl]),skill=skill0,rmse=avg(loss),hold=tot,
                angle=avg(alignment(pred[:,:,0],y)),size=div(step),meanRank=avg(rank),
                floor=avg(floor),inside=avg(inside),ceiling=G.points(avg(floor),tot),
                unused=gainpoints(loss-floor),event=avg(good),zero=avg(truezero),
                forecast=avg(win),calibrated=avg(obs[:,:,0]),margin=gainpoints(marg),
                nominal=gainpoints(prior-post),residual=gainpoints(cap),prior=div(prior),
                post=div(post),unresolved=div(miss),atom=avg(atom),
                effective=avg(np.exp(ent)),aperture=avg(aperture),pulse=avg(pulse))
            rows["routes"].append(row)
            for j,name in enumerate(CANDIDATES):
                z=err[:,:,j] if j<err.shape[2] else best
                rows["oracle"].append(dict(**meta,candidate=name,rmse=avg(z),
                    skill=G.points(avg(z),tot),event=avg(z<h),
                    first=avg(choices==j)if j<err.shape[2]else 1.,
                    improves=avg(z<loss),benefit=gainpoints(loss-z)))
            probes=[*(d[:,:,j]for j in range(64,72)),*(d[:,:,j]for j in range(76,80)),
                    *(ev[:,:,j]for j in (9,11,12,28,31,34,37,40)),miss,aperture,pulse]
            assert len(probes)==len(DIAGNOSTICS)
            for label,v in zip(DIAGNOSTICS,probes):
                val=v[:,sl]
                rows["diagnostic"].append(dict(**meta,probe=label,mean=val.mean(),
                    low=np.percentile(val,10),median=np.median(val),high=np.percentile(val,90)))
            for label,signal in (("chance",obs[:,:,0]),("support",obs[:,:,2]),
                    ("slope",slope),("allowance",possible-epsilon),("limit",limit),
                    ("margin",d[:,:,70]),("event",win),("phase",ev[:,:,34]),
                    ("profile",ev[:,:,11]),("lag",ev[:,:,3]),("act",step/rate)):
                for num,idx in partition(signal[:,sl]):
                    f=lambda v:v[:,sl][idx].mean()
                    base=f(h)
                    rows["frontier"].append(dict(**meta,estimator=label,quartile=num,
                        n=idx[1].shape[1],score=f(signal),rmse=f(loss),hold=base,
                        gain=G.points(f(loss),base),event=f(good),chance=f(obs[:,:,0]),
                        forecast=f(win),floor=f(floor),step=f(step),
                        brier=f((obs[:,:,0]-good)**2),failed=f((loss>h)&selected)))
            if k not in A.PANELS:continue
            for label,test in (("all",np.ones_like(selected)),("slope",eligible),
                    ("noSlope",~eligible),("acts",selected),("hold",~selected),
                    ("high",obs[:,:,0]>=.75),("wrong",(loss>h)&selected),
                    ("strict",(limit>epsilon+.02)&selected),("law",win>=.75),
                    ("out",obs[:,:,2]<.5)):
                mask=test[:,sl]
                take=lambda v:float(v[:,sl][mask].mean())if np.any(mask)else np.nan
                rows["subgroups"].append(dict(**meta,group=label,n=mask.sum(),
                    coverage=mask.mean(),hold=take(h),rmse=take(loss),event=take(good),
                    lost=take(loss>h),probability=take(obs[:,:,0]),nominal=take(win),
                    ceiling=G.points(take(floor),take(h)),skill=G.points(take(loss),take(h)),
                    shortfall=take(marg-skill),radius=take(possible),limit=take(limit)))
            for threshold in (0.,.03,.06,.12,.18,.24,.30,.40,.49):
                test=selected&(limit>threshold)
                rows["contamination"].append(dict(**meta,epsilon=threshold,any=avg(possible>threshold),
                    approved=avg(test),benefit=gainpoints(skill*test),correct=avg(good&test),
                    negative=avg((loss>h)&test),nominal=gainpoints((prior-post)*test),
                    lower=gainpoints(((1.-threshold)*(prior-post)-threshold*step)*test)))
            delta=np.maximum(loss-floor,0.)
            for key,risk in (("projection",h-floor),("remaining",delta),
                             ("law",prior-post),("value",skill),("gap",cap),
                             ("lower",marg),("bias",marg-skill),
                             ("lawBrier",(win-good)**2),("sourceBrier",(obs[:,:,0]-good)**2)):
                v=boot(risk,k,draws)
                rows["gaps"].append(dict(**meta,source=key,**gain(v)))
            # Keep distinct runs and the average seed loss for audit.
            uid=units(k)[1]
            for u in np.unique(uid):
                i=uid==u
                av=lambda f:f[:,sl][:,i].mean()
                denom=av(h)
                rows["groups"].append(dict(**meta,unit=u,n=i.sum(),hold=denom,
                    rmse=av(loss),skill=G.points(av(loss),denom),floor=av(floor),
                    positive=av(good),event=av(win),radius=av(possible),step=av(step),
                    chance=av(obs[:,:,0]),brier=av((obs[:,:,0]-good)**2)))
            for j in range(S):
                for label,values in (("loss",loss),("margin",marg),("gap",cap),
                        ("unexplained",delta),("overclaim",marg-skill)):
                    indexes=np.arange(A.N)[sl]
                    i=indexes[np.argmax(values[j,sl])]
                    rows["influence"].append(dict(**meta,cause=label,seed=P.SEEDS[j],window=int(i),
                        value=values[j,i],hold=h[j,i],loss=loss[j,i],floor=floor[j,i],
                        rate=rate[j,i],slope=slope[j,i],distrust=epsilon[j,i],limit=limit[j,i],
                        margin=marg[j,i],step=step[j,i],chance=obs[j,i,0],forecast=win[j,i]))


def compare(rows,budget,panels,errors):
    # Compare the two training signals before and after the identical decision
    # rule. Report leave-one-medium and leave-one-run sensitivity separately.
    primary=A.ARMS.index(A.PRIMARY+".network")
    pools=groups()
    for panel,v in panels.items():
        for name in FOCUS:
            for suffix,key in (("network",primary),("raw",0)):
                target="Escape."+name+"."+suffix
                idx=A.ARMS.index(target)
                rows["ablate"].append(dict(clock=budget,panel=panel,rival=target,
                      **B.difference(v[:,key],v[:,idx])))
        if panel not in ("Mantle1","Mantle2","Devito"):continue
        _,u=units(panel)
        orig=errors[:,A.CUT[panel]]
        for k in np.unique(u):
            a=orig[:,u!=k].mean((0,1))
            a=a/a[HOLD]
            for key in ("matched","current","all"):
                idx=pools[key]
                j=idx[a[idx].argmin()]
                rows["unitsensitivity"].append(dict(clock=budget,panel=panel,omit=k,
                    remaining=int((u!=k).sum()),group=key,rival=A.ARMS[j],risk=a[0],
                    opponent=a[j],gain=100.*(a[j]-a[0]),reduction=G.points(a[0],a[j])))


def packet(home,pin,archive,digest):
    doc = audit.check(R.locked(home/A.RECORD,pin))
    assert H.checksum(archive) == digest
    with np.load(archive,allow_pickle=False) as z:
        assert set(z.files)=={"commitment","local","target",*A.TRACES}
        assert str(z["commitment"])==pin and str(z["local"])==doc["local"]
        y = z["target"].astype(float)
        refs = {k:z[k] for k in A.TRACES}
    assert y.shape==(A.N,160) and np.isfinite(y).all()
    root = A.outputs(home,doc["code"])
    for k in R.NUMERIC:
        f = root/(A.MODE+"_"+k+".npz")
        assert H.checksum(f)==doc["files"][f.name]
        with np.load(f,allow_pickle=False) as z:
            assert str(z["input"])==doc["input"] and str(z["arm"])==k
            refs[k] = z["output"][A.RESTORE].astype(float)
    refs["Hold"] = np.zeros((A.COUNT,16))
    assert set(refs)==set(R.REF) and all(v.shape==(A.COUNT,16) and np.isfinite(v).all()
                                     for v in refs.values())
    return doc,y,refs


def normalize_output(v):
    a=np.asarray(v,dtype=float).reshape(len(A.UNITS),A.N,-1)
    return np.ascontiguousarray(a/np.asarray([k[0]for k in A.UNITS])[:,None,None])


def restore(v):
    return normalize_output(v[A.RESTORE])


def forecast(home,doc,clock):
    root=A.outputs(home,doc["code"])
    for i,seed in enumerate(P.SEEDS):
        for j,arm in enumerate(A.METHODS):
            name=R.key(A.MODE,arm,seed,clock)
            f=root/(name+".npz")
            m=root/(name+".json")
            assert H.checksum(f)==doc["files"][f.name] and H.checksum(m)==doc["records"][m.name]
            d=audit.load(f,arm)
            rec=json.loads(m.read_bytes())
            audit.rawrate(rec)
            yield i,j,d,np.asarray(rec["raw_rate"])
        print("evaluated",clock,i+1,flush=True)


def models(rows,clock,y,refs,stream):
    # Normalized delivered risks for all three conventions. Keep the
    # complete low-dimensional arrays only for the declared mechanisms.
    t=np.ascontiguousarray(y[:,I.CORE])
    z=region_loss(np.zeros_like(t),t)
    fill=lambda *dims:np.full(dims,np.nan)
    err=fill(S,len(A.UNITS),A.N,len(A.ARMS))
    probs=fill(S,A.N,5,len(READERS))
    losses=fill(S,A.N,5)
    pred=fill(S,A.N,len(MEANS),16)
    info=fill(S,A.N,80)
    # Retain native central event probabilities for all point estimators.
    chosen=fill(S,A.N,2*len(A.METHODS))
    ev=fill(S,A.N,136)
    audit_info=fill(S,A.N,13)
    obs=fill(S,A.N,4)
    unit=fill(S,len(A.UNITS)-1,A.N,len(A.ARMS))
    strip=fill(S,A.N,len(A.STRIP),4)
    hold=G.rms(y.reshape(A.N,4,40))
    for j,k in enumerate(R.REF):
        v=normalize_output(refs[k])
        err[:,:,:,HOLD+j]=G.rms(v-t)
        unit[:,:,:,HOLD+j]=G.rms(v[1:]-v[:1])
    assert np.array_equal(err[0,0,:,HOLD],z[:,0])
    for i,j,d,freq in stream:
        arm=A.METHODS[j]
        native=d["deep"].astype(float)
        raw=restore(native)
        adj=restore(native*d["factor"][:,None])
        for k,w in enumerate((raw,adj)):
            err[i,:,:,2*j+k]=G.rms(w-t)
            unit[i,:,:,2*j+k]=G.rms(w[1:]-w[:1])
        ix=A.RESTORE[:A.N]
        chosen[i,:,2*j]=d["chance"][ix,0]
        chosen[i,:,2*j+1]=d["confidence"][ix,0]
        if arm+".network" in A.BARE:
            net=restore(d["detail"][:,:16])
            a=A.ARMS.index(arm+".network")
            err[i,:,:,a]=G.rms(net-t)
            unit[i,:,:,a]=G.rms(net[1:]-net[:1])
        if arm in MEANS:
            pred[i,:,MEANS.index(arm)]=raw[0]
        if arm==A.PRIMARY:
            info[i]=d["detail"][ix]
            audit_info[i]=witness(d,t)
            ev[i]=d["testimony"][ix]
            obs[i]=np.column_stack((d["chance"][ix,0],d["shade"][ix,0],
                                    d["support"][ix],d["trust"][ix]))
            losses[i]=region_loss(raw[0],t)
            assert np.array_equal(losses[i,:,0],err[i,0,:,0])
            a=d["chance"][ix]
            probs[i]=np.stack((a,np.broadcast_to(freq,a.shape),np.full_like(a,.5),
                      d["shade"][ix],np.broadcast_to(C.logistic(d["score"][ix].astype(float))[:,None],a.shape)),2)
        if arm in A.STRIP:
            s=d["strip"][ix].astype(float)
            strip[i,:,A.STRIP.index(arm)]=G.rms((s-y).reshape(A.N,4,40))
    for a in (err,unit,chosen,probs,info,pred,losses,strip,ev,obs,audit_info):
        assert np.isfinite(a).all()
    for k,sl in A.GROUPS.items():
        denom=z[sl,0].mean()
        for j in range(len(A.UNITS)-1):
            u=unit[:,j,sl].mean((0,1))
            for m,name in enumerate(A.ARMS):
                rows["units"].append(dict(clock=clock,encoding=CONVENTIONS[j+1],
                    panel=k,rival=name,disagreement=u[m],scaled=u[m]/denom))
        for j,table in enumerate(("raw_confidence","adjusted_confidence")):
            p=chosen[:,sl,j::2]
            event=err[:,0,sl,j:2*len(A.METHODS):2]<z[None,sl,:1]
            for m,name in enumerate(A.METHODS):
                a=p[:,:,m]
                b=event[:,:,m]
                rows[table].append(dict(clock=clock,panel=k,arm=name,probability=a.mean(),
                    event=b.mean(),brier=np.square(a-b).mean()))
        for j,name in enumerate(A.STRIP):
            for step in range(4):
                v=strip[:,sl,j,step].mean()
                ref=hold[sl,step].mean()
                rows["strip"].append(dict(clock=clock,panel=k,arm=name,step=step-1,
                    rmse=v,hold=ref,skill=G.points(v,ref)))
    return err,probs,losses,z,pred,info,ev,obs,audit_info


def evaluate(pairs,folder,code,pin,digest,y,draws=B.DRAWS):
    rows={k:[] for k in TABLES}
    clocks=[]
    previous=None
    for clock,refs,stream in pairs:
        clocks.append(clock)
        err,prob,loss,hold,pred,info,ev,obs,audit_info=models(rows,clock,y,refs,stream)
        if previous is not None:
            assert np.array_equal(previous,err[...,HOLD:])
        previous=err[...,HOLD:].copy()
        for i,tag in enumerate(CONVENTIONS):
            panels=field(rows,clock,tag,err[:,i],draws)
            if i==0:
                compare(rows,clock,panels,err[:,i])
            del panels
            print("field",clock,tag,draws,flush=True)
        probability(rows,clock,prob,loss,hold,draws)
        mechanism(rows,clock,pred,info,np.ascontiguousarray(y[:,I.CORE]),draws,ev,obs,audit_info)
        del err,prob,loss,hold,pred,info,ev,obs,audit_info
        print("mechanism",clock,flush=True)
    assert tuple(clocks)==P.CLOCKS
    for k in TABLES:
        G.table(folder/(k+".csv"),rows[k])
    sweep={}
    for pool in ("matched","prior","current","all"):
        q=[r["stable"] for r in rows["decision"] if r["group"]==pool and
           r["encoding"]=="native" and r["panel"] in PRIMARY_PANELS]
        assert len(q)==14
        sweep[pool]=int(all(q))
    record=dict(code=code,pin=pin,packet=digest,draws=draws,
        files={k:H.checksum(folder/k) for k in FILES},
        counts={k:len(rows[k]) for k in TABLES},sweep=sweep)
    receipt=H.receipt(folder/"manifest.json",record)
    print("results",record["counts"],receipt,flush=True)
    return receipt


def run(home,pin,archive,digest,output):
    doc,y,refs=packet(home,pin,archive,digest)
    folder=home/"evaluation30"/pin
    pairs=((b,refs,forecast(home,doc,b))for b in P.CLOCKS)
    receipt=evaluate(pairs,folder,doc["code"],pin,digest,y)
    G.archive(folder,[*FILES,"manifest.json"],output)
    return receipt,H.checksum(output)
