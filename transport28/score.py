"""H28 sealed evaluation. NumPy only and no fitting, on the storage host."""
from pathlib import Path
import json
import numpy as np
from . import plan as A, audit
from continuum25 import geometry as G, reliability as C, resampling as B
I,H,R,P=A.I,A.H,A.R,A.P
S=len(P.SEEDS)
HOLD=A.ARMS.index("Hold")
NAME=A.PRIMARY+".raw"
DIRECT=tuple("Transfer."+c for c in ("Mirror","Unpaired","Strong","WideDirect","Direct"))
PRIOR=DIRECT+("Transfer.Diffuse",)
CONVENTIONS=("native","offset","scaled")
MACROS={"systems":(.125,.125,.125,.125,.25,.25),"six":(1./6,)*6,
        "withoutDEIM":(.125,.125,.125,.125,0.,.5)}
COMPONENTS=("constant","low","middle","high","spatial","joint")
PIV=tuple("PIV"+e for e in A.EXPERIMENTS)
PANELS=tuple(A.GROUPS)+tuple(MACROS)
READERS=("chance","source","half","shade","centralHead")
CONTROLS=("Anchor","Dephase","NoWave","NoBand","NoDrift","Edges","Levels",
          "Nominal","Free","Control","Average","NoSupport","Diffuse","Independent",
          "Strong","WideDirect","Same","Contrast","Uniform","Global","Diagonal",
          "NoCorrection","Tangent","Mirror","Flat","General")
MEANS=tuple("Transfer."+k for k in CONTROLS)
TAGS=("fitted","wave","drift","unresolved")
TABLES=("risk","comparisons","seeds","envelopes","decision","units","paths",
        "modes","regions","calibration","retained","mechanism","alternative",
        "raw_confidence","adjusted_confidence","alignment","strip")
FILES=tuple(k+".csv" for k in TABLES)
assert S==8 and len(A.ARMS)==220 and NAME==A.ARMS[0] and HOLD==214
assert set(MEANS)<=set(A.COMPARATORS)


def groups():
    def ids(keys):
        return [A.ARMS.index(k) for k in keys]
    def both(keys):
        return ids(tuple(k+"."+v for k in keys for v in R.VERSIONS))
    controls=both(PRIOR)
    same=both(P.ALL)+controls
    return dict(current=same+ids(R.REF),matched=same,prior=controls,
                direct=both(DIRECT),directRaw=ids([k+".raw"for k in DIRECT]),
                previous=both(P.ALL),classical=ids(R.REF),all=list(range(1,len(A.ARMS))))


def boot(x,panel,draws):
    """Leading dimensions are seed, window. Only wave starts are resampled."""
    z=x[:,A.GROUPS[panel]]
    assert z.shape[0]==S
    if panel in A.PANELS[:4]:
        stream=("Wave-Layer","Wave-Gauss","strata","bumps")[A.PANELS.index(panel)]
    else:
        stream="Collision"
        z=z.mean(1,keepdims=True)
    v=B.distribution(z.reshape(*z.shape[:2],-1),stream,np.arange(z.shape[1]),draws)
    return v.reshape((len(v),)+z.shape[2:])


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
        scores[k]=v/v[:,HOLD:HOLD+1]
        for j,arm in enumerate(A.ARMS):
            rows["risk"].append(dict(clock=clock,encoding=encoding,panel=k,rival=arm,
                rmse=v[0,j],hold=v[0,HOLD],pooledSkill=G.points(v[0,j],v[0,HOLD])))
    scores["PIV"]=sum(scores[k] for k in PIV)/5.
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
                # First average the five run-wise risks within each PIV method.
                # The same model is required across the five experiments.
                v={t:scores[t][:,idx] for t in A.PANELS}
                z=aggregate({t:r.min(1) for t,r in v.items()},MACROS[k])
                assert np.all(z<=best+1.e-10)
                which=" | ".join(A.ARMS[idx[r[0].argmin()]] if w>0 else "excluded"
                                 for r,w in zip(v.values(),MACROS[k]))
                d=dict(**meta,group=key,rule="perPanel",rival=which,**B.difference(left,z))
                rows["envelopes"].append(d)
            if k in A.PANELS+tuple(MACROS) and key in ("matched","prior","current","all"):
                rows["decision"].append(d.copy())
    return scores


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


def mechanism(rows,budget,pred,d,y,draws):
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
    for panel,sl in A.GROUPS.items():
        meta=dict(clock=budget,panel=panel)
        # Geometry in the native convention, independent components of the error.
        val=np.concatenate((norms,np.broadcast_to(target[:,None],(S,A.N,1,len(COMPONENTS)))),axis=2)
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
            speed=wave[:,:,0].mean(),launchMass=wave[:,:,1].mean(),width=flow[:,:,0].mean(),
            rollMass=flow[:,:,1].mean(),fast=d[:,sl,76].mean(),rate=d[:,sl,77].mean(),
            concentration=d[:,sl,78].mean(),ratio=d[:,sl,79].mean()))
        for k,n in enumerate(COMPONENTS):
            u=margin[:,sl,k]
            rows["mechanism"].append(dict(**meta,band=n,negative=(u<0.).mean(),
                mean=u.mean(),supportMin=slack[:,sl,k].min()))
        for j,name in enumerate(("network","first","second","weak")):
            v=d[:,sl,j*16:(j+1)*16]
            rows["alternative"].append(dict(**meta,mean=name,
                risk=G.ratio(G.rms(v-y[sl]).mean(),G.rms(y[sl]).mean()),
                size=G.ratio(G.rms(v).mean(),G.rms(y[sl]).mean()),
                cosine=alignment(v,y[sl]).mean()))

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
    chosen=fill(S,A.N,HOLD)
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
        if arm in MEANS:
            pred[i,:,MEANS.index(arm)]=raw[0]
        if arm==A.PRIMARY:
            info[i]=d["detail"][ix]
            losses[i]=region_loss(raw[0],t)
            assert np.array_equal(losses[i,:,0],err[i,0,:,0])
            a=d["chance"][ix]
            probs[i]=np.stack((a,np.broadcast_to(freq,a.shape),np.full_like(a,.5),
                      d["shade"][ix],np.broadcast_to(C.logistic(d["score"][ix].astype(float))[:,None],a.shape)),2)
        if arm in A.STRIP:
            s=d["strip"][ix].astype(float)
            strip[i,:,A.STRIP.index(arm)]=G.rms((s-y).reshape(A.N,4,40))
    for a in (err,unit,chosen,probs,info,pred,losses,strip):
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
            event=err[:,0,sl,j:HOLD:2]<z[None,sl,:1]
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
    return err,probs,losses,z,pred,info


def evaluate(pairs,folder,code,pin,digest,y,draws=B.DRAWS):
    rows={k:[] for k in TABLES}
    clocks=[]
    previous=None
    for clock,refs,stream in pairs:
        clocks.append(clock)
        err,prob,loss,hold,pred,info=models(rows,clock,y,refs,stream)
        if previous is not None:
            assert np.array_equal(previous,err[...,HOLD:])
        previous=err[...,HOLD:].copy()
        for i,tag in enumerate(CONVENTIONS):
            field(rows,clock,tag,err[:,i],draws)
            print("field",clock,tag,draws,flush=True)
        probability(rows,clock,prob,loss,hold,draws)
        mechanism(rows,clock,pred,info,np.ascontiguousarray(y[:,I.CORE]),draws)
        print("mechanism",clock,flush=True)
    assert tuple(clocks)==P.CLOCKS
    for k in TABLES:
        G.table(folder/(k+".csv"),rows[k])
    sweep={}
    for pool in ("matched","prior","current","all"):
        q=[r["stable"] for r in rows["decision"] if r["group"]==pool and
           r["encoding"]=="native" and r["panel"] not in ("six","withoutDEIM")]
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
    folder=home/"evaluation28"/pin
    pairs=((b,refs,forecast(home,doc,b))for b in P.CLOCKS)
    receipt=evaluate(pairs,folder,doc["code"],pin,digest,y)
    G.archive(folder,[*FILES,"manifest.json"],output)
    return receipt,H.checksum(output)
