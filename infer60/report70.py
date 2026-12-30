"""Release the disjoint public comparison and label all repeated panels."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from . import statistics70 as st,book70 as b,reduce70 as score,audit70
from .book70 import ar,TICKS,GAPS,NAMES,SLOTS,PANELS,table
from .report69 import archive
from .report68 import average
from .report import read

ADDITIONAL=dict(paid=("NoPast","NoField","NoSlope"),
             decision=("NoProxy","NoAnalog","Uniform","Matched","WithinHole","Fixed"),joint=())


def assess(effects,groups,coverage):
    index={}
    for r in effects:
        key=(int(r["gap"]),r["clock"],r["view"],r["scheme"],r["panel"],r["reference"])
        assert key not in index,key
        index[key]=r
    cases={(int(v["gap"]),v["clock"],v["view"],v["panel"],v["reference"]):v for v in groups}
    selected={(int(v["gap"]),v["clock"],v["panel"],float(v["coverage"])):v for v in coverage
               if v["reference"]=="Flat"}
    checks=[]
    summary={}
    for g in GAPS:
        track={}
        for view in st.VIEWS:
            def record(s,p,r,test,x):
                ok=x!="" and np.isfinite(float(x))
                if ok:ok=float(x)<=1.01 if test=="ratio_high"else float(x)>0.
                checks.append(dict(gap=g,clock=tick,view=view,scheme=s,panel=p,
                            reference=r,field=test,value=x,passed=int(ok)))
            for tick in TICKS:
                for scheme in st.SCHEMES:
                    for p in st.LABELS:
                        refs=("Envelope","Paired")
                        if p=="Mean":refs+=("Single","PairedSingle")
                        for ref in refs:
                            r=index[g,tick,view,scheme,p,ref]
                            for k in ("low","ratio_high"):record(scheme,p,ref,k,r[k])
                    for ref in ADDITIONAL[view]:
                        record(scheme,"Mean",ref,"low",index[g,tick,view,scheme,"Mean",ref]["low"])
                for p in ("G022","G078"):
                    for ref in ("Envelope","Paired"):
                        r=cases.get((g,tick,view,p,ref),{})
                        record("Individual",p,ref,"gain",r.get("gain",""))
                if view=="paid":
                    for p in b.PRIMARY:
                        one=selected[g,tick,p,1.]["accept_cost"]
                        half=selected[g,tick,p,.5]["accept_cost"]
                        gain=float(one)-float(half)if ""not in (one,half)else""
                        record("Half",p,"Flat","loss_decrease",gain)
            items=[d for d in checks if d["gap"]==g and d["view"]==view]
            track[view]=dict(requirements=len(items),met=sum(q["passed"]for q in items),
                passed=all(q["passed"]for q in items))
        summary[str(g)]=dict(views=track,passed=all(q["passed"]for q in track.values()))
    return summary,checks


def combine(home,key):
    seal=b.registered(home,key,b.FORECAST)
    lock=b.registered(home,seal["parent"],b.PURCHASE)
    b.identities(home)
    b.past.sealed(home,b.OLD)
    dst=home/b.REPORT
    dst.mkdir(exist_ok=True,parents=True)
    merged=defaultdict(list)
    runs={}
    stages={}
    for i in SLOTS:
        root=score.path(home,i)
        f=root/"proof.json"
        runs[i]=ar.stamp(f)
        d=ar.get(f)
        assert d["seal"]==key and d["slot"]==i and len(d["files"])==32
        for name,sha in d["files"].items():assert sha==ar.stamp(root/(name+".npz"))
        for name,sha in d["tables"].items():merged[name].extend(read(root/(name+".csv"),sha))
        q=home/b.AUDIT/(str(i)+".csv")
        receipt=ar.get(q.with_suffix(".json"))
        assert receipt["seal"]==key and receipt["slot"]==i and receipt["proof"]==runs[i]
        assert receipt["maximum"]<audit70.TOL
        rows=list(read(q,receipt["sha"]))
        assert len(rows)==32 and sum(int(r["points"])for r in rows)==receipt["points"]
        assert sum(int(r["scale_points"])for r in rows)==receipt["scaled"]
        merged["checks"].extend(rows)
    for i,(tick,g,scheme) in enumerate(st.JOBS):
        root=home/b.STATS/str(i)
        f=root/"proof.json"
        stages[i]=ar.stamp(f)
        doc=ar.get(f)
        assert (doc["slot"],doc["clock"],doc["gap"],doc["scheme"],doc["seal"])==(i,tick,g,scheme,key)
        assert doc["parents"]==list(runs.values()) and doc["seed"]==st.SEED and doc["draws"]==st.DRAWS
        for name,sha in doc["files"].items():
            view,kind=name.split(".")[0].split("_")
            assert view in st.VIEWS+NAMES and kind in ("effects","ranks","seeds","grouped","perseed")
            rows=list(read(root/name,sha))
            assert all((row["clock"],int(row["gap"]),row["view"])==(tick,g,view) for row in rows)
            if kind=="ranks":
                assert scheme==st.SCHEMES[0]
                if view=="joint":
                    assert len(rows)>=len(st.LABELS)*len(st.names(view))
                    kind="joint_"+tick+"_"+str(g)
            if kind=="effects":
                assert len(rows)==(len(st.subsets(view))+2)*3
            merged[kind].extend(rows)
    assert len(merged["checks"])==256 and len(merged["direction"])==len(merged["evidence"])==256
    n=sum(int(r["points"])for r in merged["checks"])
    extra=sum(int(r["scale_points"])for r in merged["checks"])
    stress=[r for r in merged["checks"]if int(r["scale_points"])]
    assert all(r["panel"]=="Scatter" and int(r["original"])==0 and
               int(r["scale_points"])==len(b.ACTIONS) for r in stress)
    assert n+extra==256*(len(b.ACTIONS)*len(b.READERS)+len(b.ALL))
    delta=max(max(float(r["max_score"]),float(r["max_unit"]))for r in merged["checks"])
    assert delta<audit70.TOL
    brief=[r for r in merged["effects"] if r["view"]in st.VIEWS and r["scheme"]==st.SCHEMES[0]]
    for q in brief:
        assert all(np.isfinite(float(q[k]))for k in ("low","high","gain","ratio","ratio_high"))
    merged["brief"]=brief
    for k in ("direction","evidence"):
        merged["mean_"+k]=list(average(merged[k],("gap","clock","panel")))
    merged["selection"]=list(average(merged["calibration"],("gap","clock","panel","reference","coverage")))
    outcome,checks=assess(merged["effects"],merged["grouped"],merged["selection"])
    merged["criteria"]=checks
    for name,sha in lock["tables"].items():merged[name].extend(read(home/b.PURCHASE/(name+".csv"),sha))
    merged["timing"].extend(read(home/b.FORECAST/"cost.csv",seal["cost"]))
    assert len(merged["fits"])==336
    inventory=dict(inputs=b.inventory(),purchases=seal["parent"],predictions=key,reductions=runs,stats=stages,
                   prng=st.SEED,draws=st.DRAWS,panels=PANELS,gaps=GAPS,readers=b.READERS,
                   choices=b.ACTIONS,primary=b.PRIMARY,counts=b.COUNTS,
                   price={str(g):b.prices("Cavity",g)for g in GAPS})
    ar.put(dst/"proof.json",inventory)
    ar.put(dst/"outcome.json",dict(primary=outcome["14"]["passed"],secondary=outcome["4"]["passed"],
               tests=outcome,comparisons=n+extra,original_accepted=n,
               original_all=not bool(stress),maximum_ordinary=delta,secondary_precision=extra,
               max_original=max(max(float(r[k])for k in ("raw_score","raw_unit"))for r in merged["checks"]),
               max_longdouble_relative=max((max(float(r[k])for k in ("cpu_rel","gpu_rel"))
                                          for r in stress),default=0.),
               scope="Shuffled history DropPair on old Scatter only. Original disagreement retained."))
    for k,rows in merged.items():
        assert rows
        table(dst/(k+".csv"),rows)
    print("checks",n,"additional",extra,delta,"gates",outcome["14"]["passed"],outcome["4"]["passed"],flush=True)
    return dst,["outcome.json","proof.json"]+[k+".csv"for k in merged]


if __name__=="__main__":
    home=Path(sys.argv[1])
    dst,names=combine(home,sys.argv[2])
    archive(home,dst,names,"results70_")
