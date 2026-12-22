"""Frozen score. The test responses enter only after prediction verification."""
import sys,json
from pathlib import Path
import numpy as np
from observatory import stats
from observatory.inputs import sha
from observatory.score import table
from . import model,menu,train,infer,prepare,seal,laws,legacy

TASKS=prepare.TASKS
PRIMARY="Direct.Cal"
CONTROLS=prepare.COMMON+tuple(a+"."+v for a in model.BASELINES for v in infer.VERSIONS)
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
        for a in ("Direct.Raw","Global.Cal","Plain.Cal","Transport.Cal"):
            one(b,a,"matched",matched)
        for name in ("Hold","Trace","Joint","Average","AKR","Direct.Raw","Transport.Cal",
                     "Pool.Cal","Global.Cal","Plain.Cal"):
            one(b,PRIMARY,name,lambda b,t:{name:data[b,t,"Active"][name]})
        for name in (PRIMARY,"Trace","Average"):
            for p in menu.POLICIES[1:]:
                one(b,name,"plan/"+p,lambda b,t:{p:data[b,t,p][name]})
        one(b,PRIMARY,"Legacy",lambda b,t:data[b,t,"Legacy"])
    return panels,macro


def audit_modes(t,b,p,raw,y,info):
    target=(y@laws.ROT)[None]
    projected=p@laws.ROT
    ref=raw@laws.ROT
    realized=(2*target-projected)*projected
    helpful=realized>0
    direct=(2*target-ref)*ref>0
    prob=info["prob"]
    score=info["score"]
    def top(s):
        med=np.median(s,1,keepdims=True)
        eq=s==med
        above=(s>med).astype(float)
        return above+eq*(s.shape[1]/2-above.sum(1,keepdims=True))/eq.sum(1,keepdims=True).clip(1)
    def skill(weight):
        return 100*(realized*weight).mean()/max(1.e-30,(target**2*weight).mean())
    def rate(x,w):
        return 100*(x*w).sum()/max(1,w.sum())
    row=dict(task=t,budget=b,alpha=info["alpha"].mean(),support=info["support"].mean(),
             avg_prob=prob.mean(),actual=direct.mean(),brier=np.mean((prob-direct)**2),
             gain_vs_half=.25-np.mean((prob-direct)**2),
             emitted_pct=100*(score>0).mean(),precision=rate(helpful,score>0),
             missed_pct=rate(direct,score<=0),coverage_nonzero=100*(projected!=0).mean())
    for key,s in (("learned",score),("analytic",info["analytic"])):
        w=top(s)
        row.update({key+"_high":rate(helpful,w),key+"_low":rate(helpful,1-w),
                    key+"_high_skill":skill(w),key+"_low_skill":skill(1-w)})
    return row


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
    metrics,timing,compute,decisions,diagnostics=[],[],[],[],[]
    data,groups,archive={},{},{}
    for t in TASKS:
        label=root/"labels"/(t+".npz")
        if sha(label)!=labels[label.name]:
            raise ValueError("test checksum")
        q=prepare.read(root/"query"/(t+".npz"))
        ans=prepare.read(label)
        if not np.array_equal(ans["group"],q["group"]):
            raise ValueError("test order")
        y=menu.movement(ans["y"])
        n=len(y)
        groups[t]=q["block"].tolist()
        h=int(q["cal_n"])
        models=[]
        for s in SEEDS:
            p=root/"pred"/(t+"."+str(s)+".npz")
            models.append(prepare.read(p))
            for k,row in json.loads(p.with_suffix(".json").read_bytes())["results"].items():
                timing.append(dict(task=t,seed=s,method=k,measurements=len(q["ids"]),**row))
            for a in model.ARMS:
                r=train.receipt(root,t,a,s)
                compute.append({k:r[k] for k in ("fold","seed","arm","seconds","cap","wall",
                                                 "steps","clock_step","steps_step","params","sha")})
        preds={k:np.stack([p[k] for p in models]) for k in models[0]}
        for j,name in enumerate(menu.POLICIES):
            ix=slice(j*(h+n)+h,(j+1)*(h+n))
            for i,k in enumerate(q["ids"][ix]):
                a,b,c=menu.ACTIONS[k]
                decisions.append(dict(task=t,policy=name,index=i,group=q["group"][i],
                                      block=q["block"][i],layout=k,sites=menu.NAMES[a],
                                      lags=4+4*b,field=menu.FIELDS[c]))
            for b in infer.BUDGETS:
                panel={k:np.broadcast_to(q[k][ix],(8,n,16)) for k in prepare.COMMON}
                for a in model.ARMS:
                    for v in infer.VERSIONS:
                        key=a+"."+v
                        panel[key]=preds[b+"."+key][:,j]
                if name=="Active":
                    info={k.split(".")[-1]:v[:,j] for k,v in preds.items() if k.startswith(b+".diag.")}
                    diagnostics.append(audit_modes(t,b,panel[PRIMARY],panel["Direct.Raw"],y,info))
                data[b,t,name]={}
                for k,p in panel.items():
                    data[b,t,name][k]=error(p,y)
                    metrics.append(summarize(t,b,name,k,p,y))
        for b in infer.BUDGETS:
            row=data[b,t,"Legacy"]={}
            for k in legacy.NAMES:
                p=np.broadcast_to(q["old_"+k],(8,n,16))
                row[k]=error(p,y)
                metrics.append(summarize(t,b,"Legacy",k,p,y))
    for (b,t,p),v in data.items():
        for k,z in v.items():
            archive[".".join((b,t,p,k))]=z
    pairs,macro=compare(data,groups)
    tables=dict(errors=metrics,contrasts=pairs,macro=macro,compute=compute,
                inference=timing,acquisition=decisions,diagnostics=diagnostics)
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
