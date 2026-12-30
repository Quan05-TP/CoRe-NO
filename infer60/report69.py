"""Release checked summaries and hashes, never fields, weights, or raw time series."""
from pathlib import Path
import sys,io,zipfile
from collections import defaultdict
import numpy as np
from . import book69 as b,statistics69 as st,reduce69 as score,audit69
from .book69 import ar,table,TICKS,GAPS,PANELS,NAMES,SLOTS
from .report import read
from .report68 import average

MECHANISMS=dict(paid=("NoHistory","NoPhase","NoFolds","SwapHistory"),
                decision=("PilotMLP","NoResidual","ShiftLocal"))
COMMON=("Envelope","Single","Paired","PairedSingle")
FIXED=("Uniform","Matched","WithinHole","Fixed")


def assess(effects):
    index={}
    for r in effects:
        k=(int(r["gap"]),r["clock"],r["scheme"],r["view"],r["panel"],r["reference"])
        assert k not in index,k
        index[k]=r
    verdict={}
    checks=[]
    for g in GAPS:
        outcome={}
        for view in st.VIEWS:
            track={}
            for clock in TICKS:
                ahead={}
                for group in ("Envelope","Paired"):
                    ahead[group]=[p for p in PANELS if
                         float(index[g,clock,st.SCHEMES[0],view,p,group]["gain"])>0.]
                track[clock]=ahead
                for cluster in st.SCHEMES:
                    def criterion(p,ref,field,rule):
                        item=index[g,clock,cluster,view,p,ref]
                        ok=float(item[field])>0 if rule=="positive" else float(item[field])<=1.01
                        checks.append(dict(gap=g,view=view,clock=clock,scheme=cluster,panel=p,
                            reference=ref,field=field,rule=rule,value=item[field],passed=int(ok)))
                    for p in st.MACRO:
                        for ref in COMMON:
                            criterion(p,ref,"low","positive")
                            criterion(p,ref,"ratio_high","at_most_1.01")
                        for ref in MECHANISMS.get(view,()):criterion(p,ref,"low","positive")
                        if view=="decision":
                            for ref in FIXED:criterion(p,ref,"low","positive")
                    for p in PANELS:
                        for ref in ("Envelope","Paired"):criterion(p,ref,"low4","positive")
            rows=[r for r in checks if r["view"]==view and r["gap"]==g]
            track.update(pass_all=all(r["passed"]for r in rows),requirements=len(rows),
                         met=sum(r["passed"]for r in rows))
            outcome[view]=track
        verdict[str(g)]=dict(views=outcome,passed=all(q["pass_all"]for q in outcome.values()))
    return verdict,checks


def combine(home,key):
    b.split(home)
    seal,original,lock,legacy=b.sealed(home,key)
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
        assert d["seal"]==key and d["slot"]==i and len(d["files"])==16
        for name,sha in d["files"].items():assert sha==ar.stamp(root/(name+".npz"))
        for name,sha in d["tables"].items():merged[name].extend(read(root/(name+".csv"),sha))
        q=home/b.AUDIT/(str(i)+".csv")
        receipt=ar.get(q.with_suffix(".json"))
        assert receipt["seal"]==key and receipt["slot"]==i and receipt["proof"]==runs[i]
        assert receipt["maximum"]<audit69.TOL
        rows=list(read(q,receipt["sha"]))
        assert len(rows)==16 and sum(int(r["points"])for r in rows)==receipt["points"]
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
            assert view in st.VIEWS+NAMES and kind in ("effects","ranks","seeds","influence")
            rows=list(read(root/name,sha))
            assert all((row["clock"],int(row["gap"]),row["view"])==(tick,g,view) for row in rows)
            if kind=="ranks":
                assert scheme==st.SCHEMES[0]
                assert len(rows)==len(st.LABELS)*len(st.names(view))
                if view=="joint":
                    kind="joint_"+tick+"_"+str(g)
            if kind=="effects":
                assert len(rows)==(len(st.subsets(view))+2)*(6+(3 if scheme=="Trajectory"else 0))
            merged[kind].extend(rows)
    assert len(merged["checks"])==128 and len(merged["evidence"])==128
    n=sum(int(r["points"])for r in merged["checks"])
    assert n==128*(len(b.ACTIONS)*len(b.READERS)+len(b.ALL))
    delta=max(max(float(r["max_score"]),float(r["max_unit"]))for r in merged["checks"])
    assert delta<audit69.TOL
    brief=[r for r in merged["effects"] if r["view"]in st.VIEWS and
           r["scheme"]=="Trajectory" and r["panel"] in st.LABELS]
    for q in brief:
        assert all(np.isfinite(float(q[k]))for k in ("low","high","gain","ratio","ratio_high"))
    outcome,checks=assess(merged["effects"])
    merged.update(brief=brief,criteria=checks)
    merged["movement"]=list(average(merged["evidence"],("gap","clock","panel")))
    merged["selection"]=list(average(merged["calibration"],("gap","clock","panel","reference","coverage")))
    for name,sha in lock["tables"].items():
        merged[name[:-4]].extend(read(home/b.PURCHASE/name,sha))
    merged["timing"].extend(read(home/b.FORECAST/"cost.csv",seal["timing"]))
    for name,sha in legacy["tables"].items():merged["old_"+name[:-4]].extend(read(home/b.ORD/name,sha))
    assert len(merged["receipts"])==416 and len(merged["old_costs"])==656
    inventory=dict(inputs=b.REGISTER,purchases=seal["lock"],legacy_purchases=lock["original"],
                   predictions=key,legacy_predictions=seal["original"],reductions=runs,stats=stages,
                   prng=st.SEED,draws=st.DRAWS,panels=PANELS,gaps=GAPS,readers=b.READERS,choices=b.ACTIONS,
                   price={str(g):b.inherited.prices(PANELS[0],g)for g in GAPS})
    ar.put(dst/"proof.json",inventory)
    ar.put(dst/"outcome.json",dict(primary=outcome["14"]["passed"],secondary=outcome["4"]["passed"],
               tests=outcome,comparisons=n,maximum=delta))
    for k,rows in merged.items():
        assert rows
        table(dst/(k+".csv"),rows)
    print("checks",n,delta,"gates",outcome["14"]["passed"],outcome["4"]["passed"],flush=True)
    return dst,["outcome.json","proof.json"]+[k+".csv"for k in merged]


def archive(home,dst,expected,prefix="results69_"):
    values={}
    for name in expected:
        f=dst/name
        assert 0<f.stat().st_size<25000000,(name,f.stat().st_size)
        values[name]=ar.stamp(f)
    ar.put(dst/"manifest.json",dict(sha256=values))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for k in sorted((*expected,"manifest.json")):
            z.writestr(zipfile.ZipInfo(k),(dst/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    out=home/(prefix+h[:12]+".zip")
    ar.write(out,buf.getvalue())
    print("archive",out.name,len(buf.getvalue()),h,flush=True)


if __name__=="__main__":
    home=Path(sys.argv[1])
    dst,names=combine(home,sys.argv[2])
    archive(home,dst,names)
