"""Verify both stages, publish every method and test the prospective criteria."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from . import score79 as s,transfer79 as tr,stats79 as st,compare79 as c
from . import feature74 as fe,store79 as db,feature76 as add,feature78 as fm
from .registry import ar,table,SLOTS,TICKS
from .report import read
from .report69 import archive

ROOT="report79a"


def records(home,group,key):
    raw,order,forecast=s.card(home,group,key)
    out=defaultdict(list)
    for i,doc in enumerate(s.reports(home,group,key)):
        source=tr.folder(home,group,"score")/str(i)
        for name,sha in doc["tables"].items():
            out[name].extend(read(source/(name+".csv"),sha))
        base=home/st.ROOT/group/str(i)
        r=ar.get(base/"proof.json")
        assert (r["group"],r["slot"],r["key"],r["draws"],r["seed"])==(group,i,key,st.N,st.SEED)
        for name,sha in r["files"].items():
            label=Path(name).stem.split("_")[-1]
            out[label].extend(read(base/name,sha))
        for spec in (order,forecast):
            k=spec["runs"][i]
            root=tr.folder(home,group,spec["phase"])/str(i)
            out["cost"].extend(read(root/"cost.csv",k["cost"]))
            assert k["weights"]==forecast["runs"][i]["weights"]
            assert k["fits"]==forecast["runs"][i]["fits"]
            if spec is forecast:out["fits"].extend(read(root/"fits.csv",k["fits"]))
        for t in TICKS:
            for role in fe.sim.ROLES:
                proof=fe.folder(home,i,role,t)/"proof.json"
                q=ar.get(proof)
                assert (q["slot"],q["role"],q["clock"])==(i,role,t)
                assert q["layout"]==ar.stamp(Path(c.l.__file__))
                assert q["paths"]==ar.stamp(Path(c.p.__file__))
                out["features"].append(dict(slot=i,role=role,clock=t,seconds=q["seconds"],
                    count=fe.sim.TOTAL,sha=ar.stamp(proof),round=74))
                f=add.folder(home,i,role,t)/"proof.json"
                z=ar.get(f)
                assert (z["slot"],z["role"],z["clock"])==(i,role,t)
                assert z["layout"]==q["layout"]and z["paths"]==ar.stamp(Path(c.old.old.old.a.__file__))
                assert {k:v["source"]for k,v in q["files"].items()}=={k:v["source"]for k,v in z["files"].items()}
                out["features"].append(dict(slot=i,role=role,clock=t,seconds=z["seconds"],
                    count=fe.sim.TOTAL,sha=ar.stamp(f),round=76))
                proof78=fm.folder(home,i,role,t)/"proof.json"
                r=ar.get(proof78)
                assert r["layout"]==z["layout"] and r["paths"]==ar.stamp(Path(c.old.m.__file__))
                assert {k:v["source"]for k,v in r["files"].items()}=={k:v["source"]for k,v in z["files"].items()}
                out["features"].append(dict(slot=i,role=role,clock=t,seconds=r["seconds"],
                    count=fe.sim.TOTAL,sha=ar.stamp(proof78),round=78))
    if group=="field":
        for p in db.NAMES[group]:
            assert raw[p]["passed"]
            for u in raw[p]["books"]:out["numerics"].extend(u["audit"])
    else:
        for p in db.NAMES[group]:
            if p=="Elastic":assert [r["units"]for r in raw[p]]==[3,3]
            for row in raw[p]:
                out["origins"].append({k:v for k,v in row.items()if k!="files"})
    trials=len(st.ladders(group))
    n=len(db.NAMES[group])
    assert len(out["checks"])==trials*n*8
    assert len(out["ranks"])==trials*(n+1)*sum(len(st.names(v))for v in st.VIEWS)
    assert len(out["fits"])==480 and len(out["features"])==96
    assert len(out["cost"])==len(out["checks"])*2
    reg=dict(inputs=forecast["inputs"],purchases=forecast["parent"],predictions=key)
    return out,reg


def average(data,cols):
    groups=defaultdict(list)
    keep=cols.split()
    for r in data:groups[tuple(r[k]for k in keep)].append(r)
    rows=[]
    for indices,group in groups.items():
        assert len(group)==8 and {int(v["slot"])for v in group}==set(SLOTS)
        item=dict(zip(keep,indices))
        for k in group[0]:
            if k in keep or k=="slot":continue
            v=[float(r[k])for r in group if r[k]!=""]
            # Do not restore a missing correlation by silently dropping a seed.
            item[k]=float(np.mean(v))if len(v)==8 else ""
        rows.append(item)
    return rows


def judge(group,out):
    units=db.NAMES[group]
    lookup={(r["clock"],int(r["gap"]),r["rate"],r["panel"],r["view"],r["reference"]):r
        for r in out["effects"]}
    assert len(lookup)==len(out["effects"])
    checks=[]
    for t,g,d in st.ladders(group):
        rate="Native"if d==1 else "Sparse"
        for p in ("Mean",)+units:
            def add(view,k,part,value,limit,ok):
                checks.append(dict(clock=t,gap=g,rate=rate,panel=p,view=view,criterion=k,
                    section=part,value=value,limit=limit,passed=int(ok)))
            def check(view,k,part,full=False):
                row=lookup[(t,g,rate,p,view,k)]
                lo=float(row["low"])
                add(view,k+"_low",part,lo,0.,lo>0.)
                if full:
                    b=float(row["ratio_high"])
                    add(view,k+"_ratio_high",part,b,1.01,b<=1.01)
            for view in st.VIEWS[:3]:
                for ref in ("Envelope","Paired","Prior"):
                    check(view,ref,"primary",True)
                    if p=="Mean":check(view,ref+"Single","primary",True)
            for name in c.l.LAYOUTS+c.RANDOM:check("decision","Vs"+name,"placement")
            # Additional attribution checks on matched ablations.
            for view,names in (("decision",c.ORDERS),("paid",c.train.MODELS)):
                for name in names[1:]:check(view,"Vs"+name,"ablation")
            subset=units if p=="Mean"else (p,)
            rows=[r for r in out["mean_calibration"]if r["clock"]==t and int(r["gap"])==g
                  and r["record"]in subset and r["reference"]=="Zero"
                  and int(r["stride"])==st.series(group,r["record"],d)]
            def avg(cov):
                z=[q["accept_cost"]for q in rows if float(q["coverage"])==cov]
                assert len(z)==len(subset)
                return float(np.mean(z))if all(a!=""for a in z)else None
            a,b=avg(.5),avg(1.)
            z=b-a if a is not None and b is not None else ""
            add("paid","select_half","coverage",z,0.,z!=""and z>0.)
    return checks

def combine(home,group,key):
    out,reg=records(home,group,key)
    for name,extra in (("parts","reader policy component"),("value","method"),
                       ("calibration","reader policy reference coverage")):
        out["mean_"+name]=average(out[name],"clock record gap stride "+extra)
    out["criteria"]=judge(group,out)
    def stats(rows):
        return dict(conditions=len(rows),passed=sum(z["passed"]for z in rows))
    gate=[r for r in out["criteria"]if r["gap"]==14 and r["rate"]=="Native"]
    tests={t:{k:stats([r for r in gate if r["clock"]==t and r["section"]==k])
                for k in sorted(set(r["section"]for r in gate))}for t in TICKS}
    ok=all(int(r["passed"])for r in out["checks"])
    passes=ok and all(r["passed"]for r in gate if r["section"]!="ablation")
    summary=dict(group=group,registered=reg,records=db.NAMES[group],readers=c.READERS,
        deterministic=c.ACTIONS,randomized=c.RANDOM,clocks=TICKS,draws=st.N,seed=st.SEED,
        inherited_fit_checkpoints=480,new_fits=0,checks=len(out["checks"]),tests=tests,
        verified=sum(int(v["checks"])for v in out["checks"]),
        largest_error=max(float(v["err"])for v in out["checks"]),audit=ok,
        primary_pass=passes,all_ablations=all(r["passed"]for r in gate if r["section"]=="ablation"),
        development=group=="replay")
    root=home/ROOT/group
    for name,rows in out.items():
        table(root/(name+".csv"),rows)
    ar.put(root/"outcome.json",summary)
    archive(home,root,sorted(k+".csv"for k in out)+["outcome.json"],"results79"+group+"_")
    print(group,"primary",passes,"checks",summary["verified"],"max",summary["largest_error"],flush=True)


if __name__=="__main__":
    path,group,key=sys.argv[1:]
    combine(Path(path),group,key)
