"""H29 sealed evaluation. NumPy only and no fitting, on the storage host."""
from pathlib import Path
import json
import numpy as np
from . import plan as A, audit
from continuum25 import geometry as G, reliability as C, resampling as B
I,H,R,P=A.I,A.H,A.R,A.P
S=len(P.SEEDS)
HOLD=A.ARMS.index("Hold")
NAME=A.PRIMARY+".raw"
DIRECT=A.ADDED[16:]
PRIOR=DIRECT+("Inverse.NoLearn","Inverse.NoEmpirical")
CONVENTIONS=("native","offset","scaled")
MACROS={"systems":(0.,0.,0.,.25,.25,.5),
        "inference":(0.,0.,0.,.5,0.,.5),
        "recurring":(1./3,1./3,1./3,0.,0.,0.)}
COMPONENTS=("constant","low","middle","high","spatial","joint")
PANELS=tuple(A.GROUPS)+tuple(MACROS)
READERS=("chance","source","half","shade","centralHead")
CONTROLS=A.OPTIONS
MEANS=A.COMPARATORS
TAGS=("fitted","wave","drift","unresolved")
TABLES=("risk","comparisons","seeds","envelopes","decision","units","paths",
        "modes","regions","calibration","retained","mechanism","alternative",
        "raw_confidence","adjusted_confidence","alignment","strip","routes",
        "oracle","diagnostic","groups","frontier","unitsensitivity","ablate","view")
FILES=tuple(k+".csv" for k in TABLES)
STREAMS=("Wave-Layer","Wave-Gauss","strata","bumps","Collision","plume")
assert S==8 and len(A.ARMS)==388 and NAME==A.ARMS[0] and HOLD==382
assert len(MEANS)==64 and len(DIRECT)==24 and len(A.METHODS)==171


def groups():
    def ids(keys):
        return [A.ARMS.index(k) for k in keys]
    def both(keys):
        return ids(tuple(k+"."+v for k in keys for v in R.VERSIONS))
    controls=both(PRIOR)
    bare=ids([k+".network"for k in DIRECT])
    same=controls+bare
    past=both(A.Y.METHODS)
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
    if k=="DevitoIn":
        # MODELS counts paired entries (two per slice). Four records per slice.
        uid=np.searchsorted(2*np.asarray(A.MODELS[1:]),it,side="right")
    elif k=="DevitoOut":
        uid=np.zeros(len(it),int)
    elif k=="Roll":
        uid=it//64
    else:
        uid=it
    return STREAMS[j],uid


def boot(x,panel,draws):
    z=x[:,A.GROUPS[panel]]
    assert z.shape[0]==S
    stream,u=units(panel)
    # Preserve case weights within unequal clusters. The upstream stream
    # keys select RNG seeds only and never source labels or source data.
    group=np.unique(u,return_inverse=True)[1]
    v=B.distribution(z.reshape(*z.shape[:2],-1),stream,group,draws)
    return v.reshape((len(v),)+z.shape[2:])


CONTRASTS={
    "DevitoIn":(("band",(.5,.5,-.5,-.5)),("width",(-.5,.5,-.5,.5)),
                ("interaction",(-1.,1.,1.,-1.))),
    "DevitoOut":(("band",(.5,.5,-.5,-.5)),("width",(-.5,.5,-.5,.5)),
                 ("interaction",(-1.,1.,1.,-1.))),
    "Roll":(("orientation",(-.5,-.5,.5,.5)),("horizontal",(-1.,1.,0.,0.)),
            ("vertical",(0.,0.,-1.,1.)))}
STRATA={"DevitoIn":("HighSmall","HighLarge","LowSmall","LowLarge"),
        "DevitoOut":("HighSmall","HighLarge","LowSmall","LowLarge"),
        "Roll":("H0","H1","V0","V1")}
PAIRWISE=("Trace","TraceJ0","FullAKR","Hold","Strong.SymWide.raw","Transfer.Anchor.raw",
          "Inverse.Wave.network","Inverse.NoLearn.raw","Inverse.NoEmpirical.raw",
          "Inverse.NoPacket.raw","Inverse.ReversePath.raw","Inverse.NoBridge.raw",
          "Inverse.LockSpeed.raw","Inverse.NoDrift.raw","Inverse.SingleScale.raw")


def paired_views(rows,budget,panels):
    # Each quartet concerns exactly one slice or one simulation window.
    # Positive = more advantage on the positive side of this contrast.
    # This is about changes in normalized skill, not two absolute RMSEs.
    pools=groups()
    for k,contrasts in CONTRASTS.items():
        columns=[panels[k+s]for s in STRATA[k]]
        _,u=units(k)
        for suf in STRATA[k]:
            assert np.array_equal(units(k+suf)[1],u[::4])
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


def mechanism(rows,budget,pred,d,y,draws,ev,obs):
    # [seed, window, variant, cell], in native units.
    assert pred.shape==(S,A.N,len(MEANS),16) and d.shape==(S,A.N,80)
    assert np.isfinite(pred).all() and np.isfinite(d).all()
    mat,g=basis()
    b=pred[:,:,0]@mat.T
    t=y@mat.T
    margin=((b*(t-b))@g)/g.sum(0)
    aa,bb=[(d[:,:,j:j+16]@mat.T) for j in (16,32)]
    # Finite precision check of both support inequalities, on both endpoints.
    slack=np.minimum(((aa-b)*b)@g,((bb-b)*b)@g)
    r=((b*b)@g)
    assert np.min(slack/(1.+r))>-1.e-5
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
        wave=d[:,sl,68:70]
        flow=d[:,sl,70:72]
        rows["paths"].append(dict(**meta,**{k:mass[...,j].mean()for j,k in enumerate(TAGS)},
            speed=wave[:,:,0].mean(),pulse=wave[:,:,1].mean(),thermal=flow[:,:,0].mean(),
            dt=flow[:,:,1].mean(),rate=d[:,sl,76].mean(),cred=d[:,sl,77].mean(),
            persistent=d[:,sl,78].mean(),ratio=d[:,sl,79].mean()))
        for k,n in enumerate(COMPONENTS):
            u=margin[:,sl,k]
            rows["mechanism"].append(dict(**meta,band=n,negative=(u<0.).mean(),
                mean=u.mean(),supportMin=slack[:,sl,k].min()))
        for j,name in enumerate(("network","first","second","slow")):
            v=d[:,sl,j*16:(j+1)*16]
            rows["alternative"].append(dict(**meta,mean=name,
                risk=G.ratio(G.rms(v-y[sl]).mean(),G.rms(y[sl]).mean()),
                size=G.ratio(G.rms(v).mean(),G.rms(y[sl]).mean()),
                cosine=alignment(v,y[sl]).mean()))

    directions(rows,budget,pred,d,y,ev,obs,draws)


FEATURES=("peak","agreement","lag1","periodic","gentle","support",
          "left0","left1","left2","left3","snr","agree","column",
          "power","signal","bestLog")
CANDIDATES=("zero","network","first","second","slow","conditional",
            "packet","plume","bridge","reverse","locked","preblend","decision")
EXPLANATIONS=("packet","reverse","columns","freeMotion","motion","temporal","wave",
              "flanks","periodic","thermal","angle","trust","reject","support","prior")
FOCUS=("WaveWide","NoSecant","NoLink","NoEdge","NoTie","NoGate","Free","SymWide",
       "WideDirect","DeepONet","Fourier","Attention","General","Tangent")


def directions(rows,budget,pred,d,y,ev,obs,draws):
    # These are descriptive diagnostics. No fitted estimator or new prediction
    # is produced from the target. Keep absolute and relative scale separate.
    assert ev.shape==(S,A.N,128) and obs.shape==(S,A.N,4)
    assert np.isfinite(ev).all() and np.isfinite(obs).all()
    final=pred[:,:,0]
    states=[np.zeros_like(final),*(d[:,:,j:j+16]for j in range(0,64,16)),
            *(ev[:,:,j:j+16]for j in range(16,128,16)),final]
    states=np.stack(states,2)
    assert states.shape==(S,A.N,len(CANDIDATES),16)
    loss=G.rms(states-y[:,None])
    mag=G.rms(states)
    align=alignment(states,y[:,None])
    # A restricted oracle excludes the two counterfactual directions.
    keep=[i for i,k in enumerate(CANDIDATES)if k not in ("reverse","locked")]
    pick=loss[:,:,keep].argmin(2)
    oracle=loss[:,:,keep].min(2)
    choices=G.rms(pred-y[:,None])
    z=loss[:,:,0]
    err=loss[:,:,-1]
    assert np.all(oracle<=err+1.e-12) and np.all(oracle<=z+1.e-12)
    # Window-level diagnostics use the same seed-paired contrasts. The
    # signs run from intervention to primary (positive = primary better).
    drop=lambda k:choices[:,:,CONTROLS.index(k)]-err
    delta=np.stack([loss[:,:,9]-loss[:,:,6],drop("ReversePath"),loss[:,:,10]-loss[:,:,8],
                    drop("LockSpeed"),drop("NoBridge"),drop("NoDrift"),drop("NoPacket"),
                    drop("NoFlank"),drop("NoWave"),drop("NoRoll"),drop("NoValue"),
                    drop("NoShift"),drop("NoReject"),drop("SingleScale"),drop("Static")],2)
    assert delta.shape==(S,A.N,len(EXPLANATIONS))
    for panel,sl in A.GROUPS.items():
        meta=dict(clock=budget,panel=panel)
        unit=z[:,sl].mean()
        winner=pick[:,sl]
        for j,name in enumerate(CANDIDATES):
            v=loss[:,sl,j]
            rows["oracle"].append(dict(**meta,candidate=name,risk=v.mean()/unit,
                size=mag[:,sl,j].mean()/unit,cosine=align[:,sl,j].mean(),
                positive=(align[:,sl,j]>0).mean(),strict=(v<z[:,sl]).mean(),
                selected=(winner==keep.index(j)).mean()if j in keep else 0.))
        features=ev[:,sl,:16].mean((0,1))
        event=(err[:,sl]<z[:,sl])
        rows["routes"].append(dict(**meta,**dict(zip(FEATURES,features)),
            prior=d[:,sl,64].mean(),pulse=d[:,sl,65].mean(),roll=d[:,sl,66].mean(),
            per=d[:,sl,67].mean(),raw=err[:,sl].mean()/unit,
            oracle=oracle[:,sl].mean()/unit,ever=(oracle[:,sl]<z[:,sl]).mean(),
            event=event.mean(),nonzero=(G.rms(final[:,sl])>0.).mean(),
            value=obs[:,sl,0].mean(),shrunken=obs[:,sl,1].mean(),
            proximity=obs[:,sl,2].mean(),trust=obs[:,sl,3].mean()))
        q=boot(np.concatenate([z[:,:,None],delta],2),panel,draws)
        for j,probe in enumerate(EXPLANATIONS):
            a=100.*G.ratio(q[:,1+j],q[:,0])
            rows["diagnostic"].append(dict(**meta,probe=probe,**gain(a)))
        if panel not in A.PANELS:continue
        # Four descriptive bins of the observable estimate, equal-sized
        # after stable sort within seed. Ties retain original case order.
        for name,values in (("chance",obs[:,:,0]),("shade",obs[:,:,1]),
                            ("inside",obs[:,:,2]),("support",ev[:,:,5]),
                            ("flank",ev[:,:,6:10].mean(2)),("agree",ev[:,:,11]),
                            ("peak",ev[:,:,0]),("lag",ev[:,:,2]),("dt",d[:,:,71])):
            xv=values[:,sl]
            order=np.argsort(xv,axis=1,kind="stable")
            for j,block in enumerate(np.array_split(order,4,axis=1)):
                use=lambda a:np.take_along_axis(a[:,sl],block,axis=1)
                base=use(z).mean()
                value=use(values)
                rows["frontier"].append(dict(**meta,estimator=name,quartile=j+1,
                    low=value.min(),high=value.max(),mean=value.mean(),count=block.shape[1],
                    event=(use(err)<use(z)).mean(),hold=base,rmse=use(err).mean(),
                    skill=G.points(use(err).mean(),base),oracle=G.points(use(oracle).mean(),base)))
        _,u=units(panel)
        for j in np.unique(u):
            idx=np.arange(A.N)[sl][u==j]
            ref=z[:,idx].mean()
            rows["groups"].append(dict(**meta,unit=j,n=len(idx),hold=ref,
                rmse=err[:,idx].mean(),skill=G.points(err[:,idx].mean(),ref),
                oracle=G.points(oracle[:,idx].mean(),ref),
                success=(err[:,idx]<z[:,idx]).mean(),prob=obs[:,idx,0].mean(),
                **{k:delta[:,idx,l].mean() for l,k in enumerate(EXPLANATIONS)}))


def compare(rows,budget,panels,errors):
    # Compare the two training signals before and after the identical decision
    # rule. Report leave-one-medium and leave-one-run sensitivity separately.
    primary=A.ARMS.index(A.PRIMARY+".network")
    pools=groups()
    for panel,v in panels.items():
        for name in FOCUS:
            for suffix,key in (("network",primary),("raw",0)):
                target="Inverse."+name+"."+suffix
                idx=A.ARMS.index(target)
                rows["ablate"].append(dict(clock=budget,panel=panel,rival=target,
                      **B.difference(v[:,key],v[:,idx])))
        if panel not in ("Roll","DevitoIn"):continue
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
    ev=fill(S,A.N,128)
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
        if arm in A.ADDED:
            net=restore(d["detail"][:,:16])
            a=A.ARMS.index(arm+".network")
            err[i,:,:,a]=G.rms(net-t)
            unit[i,:,:,a]=G.rms(net[1:]-net[:1])
        if arm in MEANS:
            pred[i,:,MEANS.index(arm)]=raw[0]
        if arm==A.PRIMARY:
            info[i]=d["detail"][ix]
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
    for a in (err,unit,chosen,probs,info,pred,losses,strip,ev,obs):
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
    return err,probs,losses,z,pred,info,ev,obs


def evaluate(pairs,folder,code,pin,digest,y,draws=B.DRAWS):
    rows={k:[] for k in TABLES}
    clocks=[]
    previous=None
    for clock,refs,stream in pairs:
        clocks.append(clock)
        err,prob,loss,hold,pred,info,ev,obs=models(rows,clock,y,refs,stream)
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
        mechanism(rows,clock,pred,info,np.ascontiguousarray(y[:,I.CORE]),draws,ev,obs)
        print("mechanism",clock,flush=True)
    assert tuple(clocks)==P.CLOCKS
    for k in TABLES:
        G.table(folder/(k+".csv"),rows[k])
    sweep={}
    for pool in ("matched","prior","current","all"):
        q=[r["stable"] for r in rows["decision"] if r["group"]==pool and
           r["encoding"]=="native" and r["panel"] not in ("inference","recurring")]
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
    folder=home/"evaluation29"/pin
    pairs=((b,refs,forecast(home,doc,b))for b in P.CLOCKS)
    receipt=evaluate(pairs,folder,doc["code"],pin,digest,y)
    G.archive(folder,[*FILES,"manifest.json"],output)
    return receipt,H.checksum(output)
