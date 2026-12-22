"""Sealed H14 scoring. No analysis sees test outcomes before the digest check."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from observatory import stats
from observatory.inputs import sha
from observatory.score import table
from observatory.h13 import legacy
from . import model,menu,train,infer,prepare,seal,laws

TASKS=prepare.TASKS
PRIMARY="Transfer.Gate"
CONTROLS=tuple(k for k in prepare.COMMON if k!="Pilot")+tuple(
    a+"."+v for a in model.BASELINES for v in infer.variants(a))
SEEDS=range(8)
def error(a,y):
    return np.sqrt(np.mean((a-y)**2,axis=-1))

def compare(data,groups,draws=10000):
    panels,macro=[],[]
    def one(b,method,label,control):
        results=[]
        for i,t in enumerate(TASKS):
            pred=data[b,t,"Active"][method]
            refs=control(b,t)
            if label=="matched":
                refs.pop(method,None)
            point,dist=stats._panel(pred,refs,groups[t],draws,129,i,i)
            point.update(stats._intervals(dist))
            stable=(point["adjusted_lower"]>0 and point["seed_wins"]==8 and point["gain_pct"]>1.e-4)
            panels.append(dict(task=t,budget=b,name=method,against=label,stable=stable,**point))
            results.append((point["gain_pct"],dist))
        macro.append(dict(budget=b,name=method,against=label,
                          gain_pct=float(np.mean([r[0] for r in results])),
                          **stats._intervals(np.mean([r[1] for r in results],axis=0))))
    def matched(b,t):
        return {k:data[b,t,"Active"][k] for k in CONTROLS}
    def anything(b,t):
        out={p+"/"+k:data[b,t,p][k] for p in menu.POLICIES for k in CONTROLS}
        out.update({"Legacy/"+k:data[b,t,"Legacy"][k] for k in legacy.NAMES})
        return out
    for b in infer.BUDGETS:
        one(b,PRIMARY,"matched",matched)
        one(b,PRIMARY,"all_plans",anything)
        for a in ("Transfer.Raw","Transfer.Cal","Blind.Gate","Static.Gate","Direct.Cal"):
            one(b,a,"matched",matched)
        for name in ("Hold","Trace","Pilot","Propagate","Mixture","AKR","Direct.Cal","Transfer.Raw",
                     "Transfer.Cal","Blind.Gate","Static.Gate","Plain.Cal"):
            one(b,PRIMARY,name,lambda b,t:{name:data[b,t,"Active"][name]})
        for name in (PRIMARY,"Trace","Propagate"):
            for p in menu.POLICIES[1:]:
                one(b,name,"plan/"+p,lambda b,t:{p:data[b,t,p][name]})
        one(b,PRIMARY,"Legacy",lambda b,t:data[b,t,"Legacy"])
    return panels,macro

def sensitivity(data,groups,families,draws=10000):
    rows=[]
    t="RB"
    x=np.asarray(groups[t])
    names,count=np.unique(x,return_counts=True)
    largest=names[count.argmax()]
    if len(names)!=6 or count.max()!=29 or len(set(families))!=10:
        raise ValueError("RB blocking")
    for b in infer.BUDGETS:
        panel=data[b,t,"Active"]
        for label,ids,take in (("initial",families,np.ones(len(x),bool)),("minority",x,x!=largest)):
            refs={k:panel[k][:,take] for k in CONTROLS}
            point,dist=stats._panel(panel[PRIMARY][:,take],refs,np.asarray(ids)[take].tolist(),draws,129,1,1)
            point.update(stats._intervals(dist))
            rows.append(dict(task=t,budget=b,blocking=label,**point))
    return rows

def audit_modes(t,b,p,raw,y,prob):
    target=(y@laws.ROT)[None]
    ref=raw@laws.ROT
    direct=(2*target-ref)*ref>0
    realized=(2*target-ref)*ref
    selected=prob>.5
    if not np.allclose((ref*selected)@laws.ROT.T,p,rtol=1.e-4,atol=1.e-6):
        raise ValueError("gate mismatch")
    def rate(mask):
        return 100*(direct*mask).sum()/max(1,mask.sum())
    mid=np.median(prob,1,keepdims=True)
    w=(prob>mid).astype(float)
    equal=prob==mid
    w+=equal*((prob.shape[1]/2-w.sum(1,keepdims=True))/equal.sum(1,keepdims=True).clip(1))
    def skill(mask):
        return 100*(realized*mask).mean()/max(1.e-30,(target**2*mask).mean())
    return dict(task=t,budget=b,avg_prob=prob.mean(),actual=direct.mean(),
                brier=np.mean((prob-direct)**2),emitted_pct=100*selected.mean(),
                precision=rate(selected),rejected=rate(~selected),accepted_skill=skill(selected),
                rejected_skill=skill(~selected),learned_high=rate(w),learned_low=rate(1-w),
                learned_high_skill=skill(w),learned_low_skill=skill(1-w))

def summarize(t,b,plan,k,p,y):
    e=error(p,y)
    a=np.mean(p*p)
    energy=np.mean(y*y)
    ref=np.asarray([5,6,9,10])
    return dict(task=t,budget=b,policy=plan,name=k,center=e.mean(),
                deep=error(p[:,:,ref],y[:,ref]).mean(),
                skill=100*(1-np.mean((p-y)**2)/energy),
                amplitude=np.sqrt(a/energy),cosine=np.mean(p*y)/np.sqrt(max(a*energy,1.e-30)))

def score(root,out,pin):
    seal.verify(root,pin)
    labels=json.loads((root/"responses.json").read_bytes())
    metrics,timing,compute,decisions,diagnostics,stages=[],[],[],[],[],[]
    data,groups,archive={},{},{}
    initial=json.loads((root/"labels"/"initial.json").read_bytes())["records"]
    digest=hashlib.sha256((json.dumps(initial,sort_keys=True,indent=2)+"\n").encode()).hexdigest()
    if digest!="112dd42d0c2da1300138fd59485376a4373acfee60e14d464f7aa773b04068d0":
        raise ValueError("initial conditions")
    family={r["group"]:r["family"] for r in initial}
    for t in TASKS:
        label=root/"labels"/(t+".npz")
        if sha(label)!=labels[label.name]:
            raise ValueError("test checksum")
        ans=prepare.read(label)
        y=menu.movement(ans["y"])
        n=len(y)
        models=[]
        for s in SEEDS:
            p=root/"pred"/(t+"."+str(s)+".npz")
            models.append(prepare.read(p))
            for k,row in json.loads(p.with_suffix(".json").read_bytes())["results"].items():
                timing.append(dict(task=t,seed=s,method=k,measurements=(n+16)*len(menu.POLICIES),**row))
            for a in model.ARMS:
                r=train.receipt(root,t,a,s)
                compute.append({k:r[k] for k in ("fold","seed","arm","seconds","cap","wall",
                                                 "steps","clock_step","steps_step","params","sha")})
        preds={k:np.stack([p[k] for p in models]) for k in models[0]}
        for b in infer.BUDGETS:
            q=prepare.read(infer.query(root,t,b))
            if not np.array_equal(ans["group"],q["group"]):
                raise ValueError("order")
            groups[t]=q["block"].tolist()
            h=int(q["cal_n"])
            info=prepare.read(root/"policies"/(t+"."+b+".npz"))
            stages.append(dict(task=t,budget=b,fixed=int(info["fixed"]),
                               design_seconds=float(info["design_seconds"]),
                               total_seconds=float(info["total_seconds"])))
            for j,name in enumerate(menu.POLICIES):
                ix=slice(j*(h+n)+h,(j+1)*(h+n))
                for i,k in enumerate(q["ids"][ix]):
                    a,span,c=menu.ACTIONS[k]
                    group=q["group"][i]
                    feat=q["feat"][ix][i,0,20:]
                    decisions.append(dict(task=t,budget=b,policy=name,index=i,group=group,
                            block=q["block"][i],initial=family[group] if t=="RB" else group,
                            layout=k,sites=menu.NAMES[a],lags=menu.MAXLAG[span],field=menu.FIELDS[c],
                            predicted_gain=q["utility"][i,k],speed=feat[4],wave=feat[8],
                            space=feat[13],temporal=feat[14],alignment=feat[15]))
                panel={k:np.broadcast_to(q[k][ix],(8,n,16)) for k in prepare.COMMON}
                for a in model.ARMS:
                    for v in infer.variants(a):
                        key=a+"."+v
                        panel[key]=preds[b+"."+key][:,j]
                if name=="Active":
                    diagnostics.append(audit_modes(t,b,panel[PRIMARY],panel["Transfer.Raw"],y,
                                                     preds[b+".diag.prob"][:,j]))
                data[b,t,name]={}
                for k,p in panel.items():
                    data[b,t,name][k]=error(p,y)
                    metrics.append(summarize(t,b,name,k,p,y))
            row=data[b,t,"Legacy"]={}
            for k in legacy.NAMES:
                p=np.broadcast_to(q["old_"+k],(8,n,16))
                row[k]=error(p,y)
                metrics.append(summarize(t,b,"Legacy",k,p,y))
    archive={".".join((*key,k)):z for key,v in data.items() for k,z in v.items()}
    pairs,macro=compare(data,groups)
    families=[r["initial"]for r in decisions if r["budget"]=="clock" and r["task"]=="RB" and r["policy"]=="Active"]
    tables=dict(errors=metrics,contrasts=pairs,macro=macro,compute=compute,stages=stages,
                sensitivity=sensitivity(data,groups,families),inference=timing,
                acquisition=decisions,diagnostics=diagnostics)
    out.mkdir(exist_ok=False,parents=True)
    for k,r in tables.items():
        table(out/(k+".csv"),r)
    np.savez_compressed(out/"center.npz",**archive)
    for k in ("seal","inventory","responses"):
        (out/(k+".json")).write_bytes((root/(k+".json")).read_bytes())
    report=dict(pin=pin,files={p.name:sha(p) for p in out.iterdir()},
                counts={k:len(a) for k,a in tables.items()})
    (out/"audit.json").write_text(json.dumps(report,indent=2,sort_keys=True))
    print(report["counts"],flush=True)


if __name__=="__main__":
    score(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
