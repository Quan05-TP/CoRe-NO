"""Open-channel transfer at the level of a record and related record pair."""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from . import score71 as sc, statistics70 as st, roles71 as p, transfer71 as tr, book70 as b
from .book70 import ar,SLOTS,TICKS,table
from .report import read
from .report68 import average
from .report69 import archive

DEST="report71a"
RUNS=tuple(k.removesuffix(".mat")for k in p.FILES)
PAIRS=tuple(k.split("_")[0]for k in RUNS[::2])
assert all(RUNS[2*j:2*j+2]==(v+"_B",v+"_NB")for j,v in enumerate(PAIRS))
SETS={**{name:[j]for j,name in enumerate(RUNS)},
      **{"Pair"+v:[2*j,2*j+1]for j,v in enumerate(PAIRS)},
      **{"Omit"+v:[i for i in range(6)if i//2!=j]for j,v in enumerate(PAIRS)},
      "Mean":list(range(6))}
REQUIRED=("Envelope","Paired","Single","PairedSingle")


def batch(home,t,s,g,key):
    sample=[sc.packed(home,i,t,s,g,key)for i in SLOTS]
    assert all(np.array_equal(x["target"],sample[0]["target"])for x in sample)
    return {k:np.stack([x[k]for x in sample])for k in sample[0]}


def compare(raw,entry,t,s,g,view,tables):
    ns=st.names(view)
    pos={name:i for i,name in enumerate(ns)}
    refs={k:np.array([pos[x]for x in group],dtype=int)for k,group in st.subsets(view).items()}
    valid=np.array([name!="Hindsight"for name in ns])
    assert set(refs["Envelope"])==set(np.flatnonzero(valid)[1:])
    group=sc.groups(entry)
    runs=np.stack([st.slice_scores(raw,view,ids)for ids in group])
    assert runs.shape==(6,8,len(ns),2)
    # Scores use all eligible holes together before any normalization.
    for panel,indices in SETS.items():
        ctx=dict(stride=s,gap=g,clock=t,view=view,panel=panel)
        series=runs[indices]
        if not np.isfinite(series).all():
            tables["unavailable"].append(dict(ctx,reason="empty run or zero denominator"))
            continue
        mean=series.mean(0)
        one=mean.mean(0)
        centered=np.searchsorted(np.sort(one[valid,0]),one[:,0])+1
        full=np.searchsorted(np.sort(one[valid,1]),one[:,1])+1
        # Keep all joint ranks for the common mean and up to 30 per record.
        rows=np.arange(len(ns))
        if view=="joint"and panel!="Mean":
            rows=np.flatnonzero((centered<=30)|(full<=10)|(rows==0))
        key="joint_"+t+"_"+p.tag(s,g) if view=="joint"and panel=="Mean" else "ranks"
        tables[key].extend(dict(ctx,method=ns[j],eligible=int(valid[j]),center=one[j,0],
                  rank=centered[j],full=one[j,1],full_rank=full[j])for j in rows)
        main=one[0]
        def effect(k,alt,labels,byseed):
            if not (alt>0.).all()or not (byseed>0.).all():
                tables["unavailable"].append(dict(ctx,reason="zero reference "+k))
                return
            delta=100.*(1.-main[0]/alt[0])
            table_row=dict(ctx,method=ns[0],reference=k,best=labels[0],best_full=labels[1],
                rank=int(centered[0]),center=main[0],rival=alt[0],gain=delta,full=main[1],
                rival_full=alt[1],ratio=main[1]/alt[1],
                wins=int((mean[:,0,0]<byseed[:,0]).sum()))
            tables["effects"].append(table_row)
            if k in REQUIRED or k in ("OldZero","OldTrace","OldAKR","NumMeanShell","NoPast",
                        "Uniform","Fixed","WithinHole","Matched","NoProxy"):
                for j in SLOTS:
                    tables["seeds"].append(dict(ctx,method=ns[0],reference=k,slot=j,
                         center=mean[j,0,0],rival=byseed[j,0],gain=100.*(1.-mean[j,0,0]/byseed[j,0]),
                         ratio=mean[j,0,1]/byseed[j,1]))
        points=series.mean(1)
        for name,ids in refs.items():
            # Per-run champion by the mean of eight seeds. Reselect the
            # champion for per-seed diagnostics, never count seeds as runs.
            candidates=points[:,ids]
            winners=ids[candidates.argmin(1)]
            champ=tuple("|".join(ns[j]for j in winners[:,q])for q in range(2))
            best=candidates.min(1).mean(0)
            individual=series[:,:,ids].min(2).mean(0)
            effect(name,best,champ,individual)
            if name in ("Envelope","Paired"):
                label="Single"if name=="Envelope"else"PairedSingle"
                rival=ids[one[ids].argmin(0)]
                names=tuple(ns[j]for j in rival)
                effect(label,one[ids].min(0),names,mean[:,ids].min(1))

def assess(effects,selection):
    idx={(r["stride"],r["gap"],r["clock"],r["view"],r["panel"],r["reference"]):r for r in effects}
    assert len(idx)==len(effects)
    sel={(int(r["stride"]),int(r["gap"]),r["clock"],int(r["run"]),float(r["coverage"])):
         r["accept_cost"]for r in selection if r["reference"]=="Flat"}
    checks=[]
    results={}
    for s,g in p.PLANS:
        outcome={}
        for v in st.VIEWS:
            def register(panel,ref,field,x):
                ok=x!=""and np.isfinite(float(x))
                if ok:ok=float(x)<=1.01 if field=="ratio"else float(x)>0.
                checks.append(dict(stride=s,gap=g,view=v,clock=t,panel=panel,reference=ref,
                                   field=field,value=x,passed=int(ok)))
            for t in TICKS:
                for panel in SETS:
                    for ref in REQUIRED:
                        r=idx.get((s,g,t,v,panel,ref),{})
                        for pred in ("gain","ratio"):
                            register(panel,ref,pred,r.get(pred,""))
                if v=="paid":
                    for j,label in enumerate(RUNS):
                        full=sel.get((s,g,t,j,1.),"")
                        half=sel.get((s,g,t,j,.5),"")
                        gain=full-half if ""not in (full,half)else""
                        register(label,"Flat","half_drop",gain)
            pick=[q for q in checks if (q["stride"],q["gap"],q["view"])==(s,g,v)]
            outcome[v]=dict(passed=all(q["passed"]for q in pick),
                met=sum(q["passed"]for q in pick),requirements=len(pick))
        results[p.tag(s,g)]=dict(passed=all(q["passed"]for q in outcome.values()),views=outcome)
    return checks,results


def combine(home,key):
    seal=tr.file(home,tr.FORE,key)
    lock=tr.file(home,tr.ORDER,seal["parent"])
    doc=b.checked(home/p.FOLDER/"inventory.json",seal["raw"])
    book=p.manifest(home,seal["raw"])
    assert ar.stamp(home/p.public.SOURCE/"public.json")==doc["public"]
    dst=home/DEST
    dst.mkdir(parents=True,exist_ok=True)
    tables=defaultdict(list)
    tables["missing"]=list(read(home/p.FOLDER/"missing.csv",doc["missing"]))
    assert len(tables["missing"])==72
    weights=b.registered(home,p.WEIGHTS,b.PURCHASE)
    reductions={}
    for i in SLOTS:
        assert seal["slots"][str(i)]["weights"]==lock["slots"][str(i)]["weights"]==weights["slots"][str(i)]["weights"]
        root,red=sc.proof(home,i,key)
        for k,h in red["tables"].items():tables[k].extend(read(root/(k+".csv"),h))
        reductions[i]=ar.stamp(root/"proof.json")
        f=home/sc.AUD/(str(i)+".csv")
        rec=ar.get(f.with_suffix(".json"))
        assert (rec["slot"],rec["seal"],rec["proof"])==(i,key,reductions[i])
        rows=list(read(f,rec["sha"]))
        assert len(rows)==8 and sum(int(r["points"])for r in rows)==rec["points"]
        tables["checks"].extend(rows)
    n=sum(int(r["points"])for r in tables["checks"])
    err=max(max(float(r[k])for k in ("max_score","max_unit"))for r in tables["checks"])
    assert n==64*(len(b.ACTIONS)*len(b.READERS)+len(b.ALL))and err<sc.audit.TOL
    for s,g in p.PLANS:
        for t in TICKS:
            packed=batch(home,t,s,g,key)
            for view in st.VIEWS+st.NAMES:
                compare(packed,book[p.tag(s,g)],t,s,g,view,tables)
    by=("stride","gap","clock","run")
    for k in ("direction","evidence"):
        tables["mean_"+k]=list(average(tables[k],by))
    tables["selection"]=list(average(tables["calibration"],by+("reference","coverage")))
    tables["criteria"],results=assess(tables["effects"],tables["selection"])
    for what in (lock,seal):
        tables[what["stage"]+"_cost"]=list(read(home/what["stage"]/"cost.csv",what["timing"]))
    tables["brief"]=[q for q in tables["effects"]if q["view"]in st.VIEWS and q["panel"]=="Mean"]
    assert len(tables["brief"])or tables["unavailable"]
    if not tables["brief"]:del tables["brief"]
    for k,rows in tables.items():
        if rows:table(dst/(k+".csv"),rows)
    meta=dict(weights=p.WEIGHTS,purchases=seal["parent"],inputs=seal["raw"],forecasts=key,
              book=book,reductions=reductions,runs=RUNS,public=doc["public"],sets=SETS,
              actions=b.ACTIONS,readers=b.READERS,prices={str(g):b.prices("Cavity",g)for g in p.GAPS})
    ar.put(dst/"proof.json",meta)
    ar.put(dst/"outcome.json",dict(primary=results[p.tag(1,14)]["passed"],conditions=results,
              comparisons=n,maximum=err))
    print("H71 verified",n,err,"primary",results[p.tag(1,14)]["passed"],flush=True)
    return dst,["proof.json","outcome.json"]+[k+".csv"for k,v in tables.items()if v]


if __name__=="__main__":
    home=Path(sys.argv[1])
    dst,names=combine(home,sys.argv[2])
    archive(home,dst,names,"results71_")
