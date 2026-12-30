"""Report H72. Preserve the named baselines and every scale."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from reach53.aperture import NAMES
from . import statistics72 as st, score72 as score, transfer72 as tr, compare72 as b
from . import laws72 as public, audit69
from .registry import ar,TICKS,SLOTS,table
from .laws72 import GAPS,NAMES as PANELS
from .report69 import archive
from .report68 import average
from .report import read

ADDITIONAL=dict(paid=("H72NoPast","H72NoSpectrum","H72NoResidual","H72NoAudit",
                 "FieldSpaceOnly","FieldNoDrift","FieldPermute","FieldRawWindow"),
             decision=("H72NoRecord","H72NoCurrent","Uniform","Matched","WithinHole","Fixed",
                 "MeasurePermute","MeasureSpaceOnly"),joint=())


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
                for p in (f"{meter}Scale{j}"for meter in PANELS for j in range(3)):
                    for ref in ("Envelope","Paired"):
                        r=cases.get((g,tick,view,p,ref),{})
                        record("Individual",p,ref,"gain",r.get("gain",""))
                if view=="paid":
                    for p in PANELS:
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
    seal=tr.file(home,tr.FORE,key)
    lock=tr.file(home,tr.ORDER,seal["parent"])
    doc=public.inventory(home,seal["raw"])
    dst=home/"report72a"
    dst.mkdir(exist_ok=True,parents=True)
    merged=defaultdict(list)
    merged["numerics"]=[d for s in PANELS for i in SLOTS for d in doc[s+str(i)]["audit"]]
    runs={}
    stages={}
    for i in SLOTS:
        root=home/score.RED/str(i)
        f=root/"proof.json"
        runs[i]=ar.stamp(f)
        d=ar.get(f)
        assert d["seal"]==key and d["slot"]==i and len(d["files"])==8
        for name,sha in d["files"].items():assert sha==ar.stamp(root/(name+".npz"))
        for name,sha in d["tables"].items():merged[name].extend(read(root/(name+".csv"),sha))
        q=home/score.AUD/(str(i)+".csv")
        receipt=ar.get(q.with_suffix(".json"))
        assert receipt["seal"]==key and receipt["slot"]==i and receipt["proof"]==runs[i]
        assert receipt["maximum"]<audit69.TOL
        rows=list(read(q,receipt["sha"]))
        assert len(rows)==8 and sum(int(r["points"])for r in rows)==receipt["points"]
        merged["checks"].extend(rows)
        ledger,fits=b.scores(home,i)
        assert ledger==seal["slots"][str(i)]["new"]==lock["slots"][str(i)]["new"]
        merged["fits"].extend(fits)
        for role in (b.base.BUILD,b.pol.STORE):
            base=home/role/str(i)
            docs=ar.get(base/"proof.json")
            times=[b.b.checked(base/(k+".json"),v)["seconds"]for k,v in docs["parts"].items()]
            merged["overhead"].append(dict(slot=i,task=role,blocks=len(times),
                       n=b.sim.COUNT,seconds=sum(times),sha=ar.stamp(base/"proof.json")))
    for i,(tick,g,scheme) in enumerate(st.JOBS):
        root=home/st.STATS/str(i)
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
    assert len(merged["checks"])==len(merged["evidence"])==64
    n=sum(int(r["points"])for r in merged["checks"])
    assert n==64*(len(b.READERS)*len(b.ACTIONS)+len(b.ALL))
    err=max(max(float(r[k])for k in ("max_score","max_unit"))for r in merged["checks"])
    assert err<audit69.TOL and len(merged["fits"])==240
    merged["mean_evidence"]=list(average(merged["evidence"],("gap","clock","panel")))
    merged["mean_bands"]=list(average(merged["bands"],("gap","clock","panel","band")))
    merged["selection"]=list(average(merged["calibration"],("gap","clock","panel","reference","coverage")))
    outcome,checks=assess(merged["effects"],merged["grouped"],merged["selection"])
    merged["criteria"]=checks
    for d in (lock,seal):merged[d["stage"]+"_cost"]=list(read(home/d["stage"]/"cost.csv",d["timing"]))
    merged["brief"]=[r for r in merged["effects"]if r["view"]in st.VIEWS and
                     r["panel"]=="Mean"and r["scheme"]==st.SCHEMES[0]]
    inventory=dict(inputs=seal["raw"],purchases=seal["parent"],predictions=key,
                   reductions=runs,stats=stages,prng=st.SEED,draws=st.DRAWS,
                   panels=PANELS,gaps=GAPS,readers=b.READERS,choices=b.ACTIONS,
                   count=public.COUNT,units=public.TOTAL,
                   price={str(g):public.grid.prices("Cavity",g)for g in GAPS})
    ar.put(dst/"proof.json",inventory)
    ar.put(dst/"outcome.json",dict(primary=outcome["14"]["passed"],secondary=outcome["4"]["passed"],
               tests=outcome,comparisons=n,maximum=err))
    for k,rows in merged.items():
        assert rows
        table(dst/(k+".csv"),rows)
    print("checks",n,err,"gates",outcome["14"]["passed"],outcome["4"]["passed"],flush=True)
    return dst,["outcome.json","proof.json"]+[k+".csv"for k in merged]


if __name__=="__main__":
    home=Path(sys.argv[1])
    dst,names=combine(home,sys.argv[2])
    archive(home,dst,names,"results72_")
