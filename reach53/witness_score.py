"""Paired risk on new fields. Resample units and seeds, never individual windows."""
from pathlib import Path
import sys
import numpy as np
from .witness_plan import PANELS,UNITS,METHODS,NEURAL,PRIMARY,NOMINEE,TICKS,KINDS,read
from .protocol import BENCHMARKS,APPLICATION
from .witness_blind import seal,root,SEEDS,verified
from .archive import get,stamp,pack,put
from .span_score import loads,rows
from .schedule import TUNESEEDS,label,RATES
from .inference import design,panel_risks

COUNTERFACTUALS=("NoWitness","Magnitude","NoPrior","NoLate","RelayPlain","DeepONet","DeepOdd",
                 "NoInteraction","DetachWitness","NaiveFlux","NoProduct","FreeGain","Senseiver","AKR")
RIVALS={
    "FullSet":tuple(k for k in METHODS if k!=NOMINEE),
    "Readers20":BENCHMARKS+("DeepONet","DeepOdd"),
    "Readers12":APPLICATION,
    "Old48":tuple(k for k in METHODS if k in NEURAL[:42]+KINDS),
    **{k:(k,)for k in COUNTERFACTUALS}}
assert len(RIVALS["Readers20"])==20 and len(RIVALS["Old48"])==48
assert all(set(v)<=set(METHODS)-{NOMINEE}for v in RIVALS.values())
GAPS=(4,8,14)
MOMENTS=("spatial","full","yy","xx","xy")
DEEP=("all","gap14")


def stats(y,x):
    # y [N,16], x [12,N,16]. Norms for decisions, moments for diagnostics.
    y=np.asarray(y,dtype=np.float64)[None]
    x=np.asarray(x,dtype=np.float64)
    a=y-y.mean(-1,keepdims=True)
    b=x-x.mean(-1,keepdims=True)
    avg=lambda z:z.mean(-1)
    return np.stack((np.sqrt(avg((a-b)**2)),np.sqrt(avg((x-y)**2)),
                     np.broadcast_to(avg(a*a),b.shape[:-1]),avg(b*b),avg(a*b)),-1)


def compress(a,idx,n):
    # Gap order is explicit. Group sums preserve flat windows.
    dist=np.asarray([l.gap for l in PRIMARY])
    by_gap=np.stack([a[dist==g].sum(0)for g in GAPS],axis=1)
    out=np.zeros((n,len(GAPS),len(MOMENTS)),np.float64)
    np.add.at(out,idx,by_gap)
    return out


def reduce(dest,blind,src,ans,panel,tick,methods=METHODS):
    meta=get(src/"manifest.json")[panel]
    f=ans/(panel+"Answer.npz")
    assert stamp(f)==meta["targets"]
    y=loads(f,"target").astype("d")
    assert y.shape==(meta["windows"],16)
    d=read(src,panel)
    # Use full record IDs for the alternative Interface3D clustering.
    fields=d["record"]if panel=="Interface3D"else d["unit"]
    units,g=np.unique(fields,return_inverse=True)
    size=len(units)
    assert size==(45 if panel=="Interface3D"else meta["units"])
    assert np.array_equal(units,np.arange(45))if panel=="Interface3D"else True
    data=np.empty((8,len(methods),size,len(GAPS),len(MOMENTS)),dtype="d")
    for j,k in enumerate(methods):
        for s in range(1 if k in KINDS else 8):
            if k in KINDS:
                base=blind/"cpu"
                obj=get(base/(panel+".json"))["data"][k]
            else:
                base=blind/str(s)
                obj=get(base/(tick+k+".json"))["data"][panel]
            x=verified(base,obj)
            data[s,j]=compress(stats(y,x),g.ravel(),size)
        if k in KINDS:data[1:,j]=data[0,j]
    assert np.isfinite(data).all()
    h=pack(dest/(panel+tick+".npz"),cost=data,unit=units)
    print(panel,tick,size,h,flush=True)
    return h


def regroup(d,panel,by_file):
    if panel!="Interface3D":return d
    assert d.shape[2]==45
    x=d.reshape(d.shape[0],d.shape[1],5,9,*d.shape[3:])
    return x.sum(3 if by_file else 2)


def collapse(d,tag):
    return d.sum(3) if tag=="all"else d[:,:,:,GAPS.index(int(tag[3:]))]


def safe(a,b):
    return float(a/b)if b>0 else None


def diagnostics(d,tick,tag,panel,methods=METHODS):
    total=d.sum((0,2))
    zero=total[methods.index("Zero"),:2]
    assert (zero>0).all()and np.all(total[:,2]==total[0,2])
    risks=total[:,:2]/zero
    per=d.sum(2)[:,:,0]*len(SEEDS)/zero[0]
    for j,k in enumerate(methods):
        _,_,yy,xx,xy=total[j]
        yield dict(tick=tick,subset=tag,panel=panel,method=k,
                   rank=1+int((risks[:,0]<risks[j,0]).sum()),spatial=risks[j,0],full=risks[j,1],
                   cosine=safe(xy,np.sqrt(xx*yy)),amplitude=safe(np.sqrt(xx),np.sqrt(yy)),
                   **{str(s):z for s,z in zip(SEEDS,per[:,j])})


def results(plan,panel,d,methods=METHODS):
    target=d[0,methods.index("Zero"),:,:2]
    assert np.array_equal(d[:,methods.index("Zero"),:,:2],np.broadcast_to(target,(len(SEEDS),)+target.shape))
    z=panel_risks(plan,panel,d[...,:2],target)
    assert np.isfinite(z).all()
    return z


def contrast(x,tick,tag,mode,nominee=NOMINEE,rivals=RIVALS,methods=METHODS,panels=PANELS):
    # x [panel, 1+seeds+replicates, reader, norm]. Each draw includes a new
    # per-panel minimizer, independently for full and spatial risk.
    a=x[:,:,methods.index(nominee)]
    for name,choices in rivals.items():
        indices=[methods.index(k)for k in choices]
        group=np.take(x,indices,axis=2)
        b=group.min(2)
        winners=np.argmin(group[:,0],axis=1)
        assert (b>0).all()
        for i,p in enumerate(panels+("Macro",)):
            if p=="Macro":
                u,v=a.mean(0),b.mean(0)
                winner=lambda j:"|".join(choices[r]for r in winners[:,j])
            else:
                u,v=a[i],b[i]
                winner=lambda j:choices[winners[i,j]]
            gain=100.*(1.-u[:,0]/v[:,0])
            ratio=u[:,1]/v[:,1]
            flips=len(SEEDS)+1
            low,high=np.quantile(gain[flips:],[.025,.975])
            lower,upper=np.quantile(ratio[flips:],[.025,.975])
            wins=int((gain[1:flips]>0).sum())
            yield dict(tick=tick,subset=tag,panel=p,cluster=mode,method=nominee,reference=name,
                       best=winner(0),spatial=u[0,0],alternative=v[0,0],gain_pc=gain[0],lo_pc=low,hi_pc=high,
                       wins=wins,full_best=winner(1),full=u[0,1],other_full=v[0,1],ratio=ratio[0],
                       lo_full=lower,hi_full=upper,passed=bool(low>0 and wins>=6 and upper<=1.01))


def macro(data,tick,tag,methods=METHODS):
    x=data[:,:9].mean(0)
    risk=x[0,:,0]
    for j,k in enumerate(methods):
        yield dict(tick=tick,subset=tag,panel="Macro",method=k,rank=1+int((risk<risk[j]).sum()),
                   spatial=risk[j],full=x[0,j,1],cosine=None,amplitude=None,
                   **{str(s):z for s,z in zip(SEEDS,x[1:,j,0])})


def analysis(dest,reps=10000):
    scores=[]
    changes=[]
    for tick in TICKS:
        raw={}
        for panel in PANELS:
            with np.load(dest/f"{panel}{tick}.npz",allow_pickle=False)as f:raw[panel]=f["cost"]
            for tag in ("all","gap4","gap8","gap14"):
                scores.extend(diagnostics(collapse(raw[panel],tag),tick,tag,panel))
        for i,mode in enumerate(("row","file")):
            sizes=dict(zip(PANELS,UNITS))
            if i:sizes["Interface3D"]=5
            plan=design(reps=reps,seed=3611931+i,sizes=sizes)
            for tag in DEEP:
                data=np.stack([results(plan,p,collapse(regroup(raw[p],p,i),tag))for p in PANELS])
                if i==0:scores.extend(macro(data,tick,tag))
                changes.extend(contrast(data,tick,tag,mode))
                if i==0:
                    comparisons={"DeepONet":("DeepONet",),"DeepOdd":("DeepOdd",)}
                    changes.extend(contrast(data,tick,tag,mode,"RelayPlain",comparisons))
                del data
    return scores,changes


def assess(contrasts,eligible):
    main=[q for q in contrasts if q["method"]==NOMINEE and q["reference"]=="FullSet"]
    assert len(main)==len(TICKS)*len(DEEP)*2*(len(PANELS)+1)
    rules=[q for q in main if q["panel"]=="Macro"]
    wins=[p for p in PANELS if all(q["lo_pc"]>0 for q in main
           if q["panel"]==p and q["subset"]=="all" and q["cluster"]=="row")]
    support=[q for q in contrasts if q["method"]==NOMINEE and q["reference"]in("NoWitness","Magnitude")
             and q["panel"]=="Macro" and q["subset"]=="all"]
    assert len(support)==8
    mechanism=all(q["lo_pc"]>0. for q in support)
    passed=eligible and len(wins)>=2 and all(q["passed"]for q in rules)
    return dict(eligible=bool(eligible),wins=wins,macro=rules,assumptions=support,
                passed=bool(passed),mechanism=bool(mechanism),joint=bool(passed and mechanism))


def costs(train,base,more,blind,extension=None):
    names=NEURAL if extension is None else extension[1].NEURAL
    past=NEURAL[:42] if extension is None else NEURAL+tuple(k for _,group in extension[2:] for k in group)
    for k in names:
        home=root(train,base,more,k,extension)
        for stage,files in (("search",(home/"search"/(label(k,r,lr)+".json")for r in TUNESEEDS for lr in RATES)),
                            ("train",(home/"models"/f"{k}_{i}.json" for i in range(8)))):
            for f in files:
                info=get(f)
                s=info["stats"]
                for tick in TICKS:
                    us=None
                    if stage=="train":
                        z=get(blind/str(info["slot"])/(tick+k+".json"))
                        us=sum(z["seconds"].values())*1.e6/z["rows"]
                    yield dict(stage=stage,tick=tick,method=k,slot=info["slot"],seed=s["seed"],lr=s["lr"],
                               parameters=s["parameters"],peak=s["peak_bytes"],training_s=s["seconds"],
                               updates=s["used"][tick][0],elapsed=s["used"][tick][1],inference_us=us,
                               data=info["training"],draw=s["draw"],eval_s=info.get("evaluation"),
                               historical=k in past)


def run(dest,blind,train,src,base,more,ans,key):
    assert stamp(blind/"sealed.json")==key
    seal(blind,train,src,base,more)
    assert stamp(blind/"sealed.json")==key
    meta=get(src/"manifest.json")
    clean=all(m["matched"]==0 and m.get("unique",m["records"])==m["records"]
              and m.get("blocks",m["records"])==m["records"] for m in meta.values())
    files={p+t:reduce(dest,blind,src,ans,p,t)for p in PANELS for t in TICKS}
    scores,effects=analysis(dest)
    rows(dest/"costs.csv",list(costs(train,base,more,blind)))
    rows(dest/"scores.csv",scores)
    rows(dest/"contrasts.csv",effects)
    verdict=assess(effects,clean)
    put(dest/"decision.json",dict(seal=key,panels=files,order=METHODS,**verdict))
    print("passed",verdict["passed"],"mechanism",verdict["mechanism"],flush=True)


if __name__=="__main__":run(*map(Path,sys.argv[1:8]),sys.argv[8])
