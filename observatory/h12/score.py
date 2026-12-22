"""Run only after checking the remote prediction seal against the independent digest."""
import json
from pathlib import Path
import sys
import numpy as np
from observatory import stats,calibrate
from observatory.inputs import sha,fold,FOLDS,TASKS
from observatory.score import table
from . import observe,infer,prepare,train,seal,model

CENTER=calibrate.CENTER
DEEP=np.array([44,45,54,55])
MATCH=model.NEURAL
PRIMARY="gain.Updated"
BASE=prepare.CPU+tuple(a+"."+k for a in MATCH for k in ("Updated","Selected","Guard"))


def rms(x):
    return np.sqrt((x.reshape(*x.shape[:2],-1)**2).mean(-1))


def evaluate(v,y):
    err=v-y
    truth=y[:,1]-y[:,0]
    pred=v[:,:,1]-v[:,:,0]
    d=pred-truth
    x=pred[:,:,CENTER]
    ref=truth[:,CENTER]
    v2=np.mean(x*x)
    d2=np.mean(ref*ref)
    if not np.isfinite(d2) or d2<=0.:
        raise ValueError("no finite change energy in this panel")
    return (dict(center=rms(d[:,:,CENTER]),deep=rms(d[:,:,DEEP]),change=rms(d),
                 field=rms(err),center_field=rms(err[:,:,:,CENTER])),
            dict(skill=100*(1-np.mean((x-ref)**2)/d2),
                 amplitude=np.sqrt(v2/d2),cosine=(x*ref).mean()/max(1.e-20,np.sqrt(v2*d2))))


def diagnostics(t,arm,key,v,y,details,errors,sd):
    from .moments import BASIS
    def modes(a):
        return (a[...,1,CENTER]-a[...,0,CENTER])@BASIS
    target=modes(y)[None,:,:]
    p=modes(v[PRIMARY])
    b=modes(v["SpectralProbe"])
    actual=(2*target-p)*p
    versus=(b-target)**2-(p-target)**2
    energy=np.mean(target**2)
    est=details[key+".estimate"]*sd[None,:,0,:]**2
    row=dict(task=t,policy=arm,budget=key,
             nonabstain_weight=details[key+".confidence"].mean(),
             transport_weight=details[key+".transport"].mean(),
             estimated_skill=100*est.mean()/energy,
             realized_skill=100*actual.mean()/energy,
             versus_prior_pp=100*versus.mean()/energy,
             predicted_positive_pct=100*(est>0).mean(),
             correct_decision_pct=100*((est>0)==(actual>0)).mean(),
             actual_positive_pct=100*(actual>0).mean())
    # Same coefficient across trajectories: avoid credit for merely ranking
    # low spatial frequencies higher. Ties at the median carry zero preference.
    bands=[]
    def report(e,kind):
        med=np.median(e,axis=1,keepdims=True)
        w=(e>med).astype(float)
        eq=e==med
        w+=eq*(e.shape[1]/2-w.sum(1,keepdims=True))/eq.sum(1,keepdims=True).clip(1)
        for side,weights in (("upper",w),("lower",1-w)):
            def avg(a):
                return (weights*a).sum()/weights.sum()
            bands.append(dict(task=t,policy=arm,budget=key,ordering=kind,side=side,
                              helpful_pct=100*avg(actual>0),wins_prior_pct=100*avg(versus>0),
                              gain_pp=100*avg(actual)/energy,vs_prior_pp=100*avg(versus)/energy,
                              sign_correct_pct=100*avg(target*p>0),
                              energy_fraction=avg(target**2)/energy))
    report(est,"learned_gain")
    report(details[key+".confidence"],"nonabstain")
    report(details[key+".analytic"],"variance_reduction")
    return row,bands


def compare(data,groups,draws=10000):
    result,macro,rb=[],[],[]
    def run(key,policy,name,label,options=None,other=None):
        cases={}
        for t in TASKS:
            panel=data[key,policy,t]
            refs=({p:data[key,p,t][name] for p in other} if other
                  else {k:panel[k] for k in options})
            cases[t]=(panel[name],refs,groups[t])
            c=stats.contrast(*cases[t],draws=draws)
            result.append(dict(task=t,budget=key,policy=policy,name=name,against=label,**c))
            if t=="RB" and name==PRIMARY and policy=="Active" and key=="clock" and label=="strong":
                for g in sorted(set(groups[t])):
                    keep=np.asarray(groups[t])!=g
                    means={k:a[:,keep].mean() for k,a in refs.items()}
                    best=min(means,key=means.get)
                    rb.append(dict(omitted=g,n=keep.sum(),best=best,
                                   gain_pct=100*(1-panel[name][:,keep].mean()/means[best])))
        for w,c in stats.macro(cases,draws=draws).items():
            macro.append(dict(weights=w,budget=key,policy=policy,name=name,against=label,**c))
    for key in infer.BUDGETS:
        for policy in prepare.ARMS:
            run(key,policy,PRIMARY,"strong",BASE)
            for label in ("SpectralProbe","Hold","Trace"):
                run(key,policy,PRIMARY,label,[label])
            if policy!="Active":
                continue
            run(key,policy,PRIMARY,"neural",[a+".Guard" for a in MATCH])
            for name in ("direct.Updated","bank.Updated","single.Updated","Pool.Updated",
                         "gain.Positive","gain.NoTransport","gain.NoAbstain","gain.Guard"):
                run(key,policy,PRIMARY,name,[name])
            for name in ("direct.Updated","bank.Updated","single.Updated","gain.Positive"):
                run(key,policy,name,"strong",BASE)
            for name in (PRIMARY,"SpectralProbe","Trace"):
                run(key,policy,name,"other policies",other=prepare.ARMS[1:])
                for p in prepare.ARMS[1:]:
                    run(key,policy,name,p,other=[p])
    return result,macro,rb


def score(root,out,pin):
    seal.verify(root,pin)
    manifest=root/"labels"/"manifest.json"
    if sha(manifest)!=seal.LABELS:
        raise ValueError("wrong responses")
    idx=json.loads((root/"selection.json").read_bytes())
    label=json.loads(manifest.read_bytes())
    errors,bands,diag,times,acquisition,obs=[],[],[],[],[],[]
    data,groups,centers={},{},{}
    for t in TASKS:
        ans=root/"labels"/(t+".test.npz")
        if sha(ans)!=label[ans.name]["sha256"]:
            raise ValueError("bad label file")
        labels=prepare.read(ans)
        if labels["group"].tolist()!=idx[t]["group"] or labels["y"].shape!=(seal.N[t],2,100):
            raise ValueError("target order")
        groups[t]=idx[t]["block"]
        y=labels["y"].astype("f8")
        n=len(y)
        q=prepare.read(root/"query"/(t+".npz"))
        with np.load(root/"cache"/(fold(t)+".npz"),allow_pickle=False) as c:
            q.update(layouts=c["layouts"],first=c["first"])
        obs.extend(observe.diagnose(q,y,t))
        u=[prepare.read(root/"pred"/f"{t}.{s}.npz") for s in range(8)]
        values={name:np.stack([r[name] for r in u]) for name in u[0]}
        for s in range(8):
            m=json.loads((root/"pred"/f"{t}.{s}.json").read_bytes())
            for a,r in m["arms"].items():
                times.append(dict(task=t,seed=s,method=a,observations=n*len(prepare.ARMS),seconds=r["seconds"],
                                  selected=int(r["selected"])))
        for j,policy in enumerate(prepare.ARMS):
            ix=slice(j*n,(j+1)*n)
            raw={k:v[:,ix] for k,v in values.items()}
            acquisition.extend(dict(task=t,policy=policy,idx=i,group=g,block=groups[t][i],
                                    partition=idx[t]["partition"][i],layout=int(q["layout"][ix][i]))
                               for i,g in enumerate(idx[t]["group"]))
            for key in infer.BUDGETS:
                a={k[len(key)+1:]:v for k,v in raw.items() if k.startswith(key+".") and v.ndim==4}
                for name in prepare.CPU:
                    physical=q[name][ix].astype("f8")*q["sd"][ix]+q["mu"][ix]
                    a[name]=np.broadcast_to(physical,(8,n,2,100))
                if len(a)!=len(model.ARMS)*3+len(prepare.CPU)+3:
                    raise ValueError("missing model")
                panel={}
                for name,p in a.items():
                    metrics,energy=evaluate(p,y)
                    panel[name]=metrics["center"]
                    centers[".".join((key,policy,t,name))]=panel[name]
                    errors.append(dict(task=t,policy=policy,budget=key,name=name,
                                       **{m:v.mean() for m,v in metrics.items()},**energy))
                row,band=diagnostics(t,policy,key,a,y,raw,panel,q["sd"][ix])
                diag.append(row)
                bands.extend(band)
                data[key,policy,t]=panel
    contrasts,macro,rb=compare(data,groups)
    compute=[]
    for t in FOLDS:
        for a in model.ARMS:
            for s in range(8):
                r=train.receipt(root,t,a,s)
                rec={k:r[k] for k in ("fold","seed","arm","seconds","steps","discarded","wall",
                                      "params","prior","clock_step","steps_step","sha")}
                rec["best"]=min(v[2] for v in r["checks"])
                rec["best512"]=min(v[2] for v in r["checks"][:7])
                rec["updated_clock"]=min(r["checks"],key=lambda v:v[2])[0]
                rec["updated_steps"]=min(r["checks"][:7],key=lambda v:v[2])[0]
                compute.append(rec)
    out.mkdir(exist_ok=False,parents=True)
    files={}
    tables=dict(errors=errors,compute=compute,inference=times,diagnostics=diag,bands=bands,observations=obs,
                contrasts=contrasts,macro=macro,leave_condition=rb,acquisition=acquisition)
    for name,v in tables.items():
        p=out/(name+".csv")
        table(p,v)
        files[p.name]=sha(p)
    # NumPy sets each ZIP entry time to the fixed 1980 epoch.
    path=out/"center.npz"
    np.savez_compressed(path,**centers)
    files[path.name]=sha(path)
    for name in ("selection.json","seal.json"):
        p=out/name
        p.write_bytes((root/name).read_bytes())
        files[p.name]=sha(p)
    summary=dict(pin=pin,labels=sha(manifest),files=files,stats=sha(stats.__file__),
                 counts={k:len(v) for k,v in tables.items()})
    (out/"audit.json").write_text(json.dumps(summary,sort_keys=True,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    score(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
