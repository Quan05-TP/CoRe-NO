"""Assemble checked H73 reports. Preserve the measurements and their failures."""
from pathlib import Path
import sys
from collections import defaultdict
from itertools import product
import numpy as np
from . import stats73 as st, score73 as s, manifest73 as d
from .registry import ar,table,checked,SLOTS,TICKS
from .report import read
from .report69 import archive
from .compare73 import weights

ROOT="report73a"
PRIMARY=(14,"Native")


def totals(home,keys):
    primary=[]
    costs=[]
    meta={}
    for src,key in zip(d.SOURCES,keys):
        book,seal,order=s.packs(home,src,key)
        meta[src]=dict(inputs=seal["raw"],purchases=seal["parent"],forecasts=key)
        path=home/d.m.ROOT/(src+".json")
        raw=checked(path,seal["raw"])
        for k,r in book.items():
            n=d.size(r)
            primary.append(dict(source=src,record=r["name"],gap=r["gap"],stride=r["stride"],id=k,
                       sites=len(r["locations"]),windows=len(r["windows"]),count=n,
                       frames=r["shape"][0],height=r["shape"][1],width=r["shape"][2],
                       exclusions=36-len(r["locations"]),checksums=" ".join(r["hashes"])))
        for spec in (order,seal):
            phase=spec["phase"]
            for x in read(d.root(home,src,phase)/"cost.csv",spec["cost"]):
                costs.append(dict(phase=phase,**x))
    return primary,costs,meta


def audit_rows(home,keys):
    data=defaultdict(list)
    for src,key in zip(d.SOURCES,keys):
        for i in SLOTS:
            folder,doc=s.proof(home,src,i,key)
            for name,sha in doc["tables"].items():
                data[name].extend(read(folder/(name+".csv"),sha))
            path=d.root(home,src,"audit")/str(i)
            check=ar.get(path/"proof.json")
            assert (check["seal"],check["source"],check["slot"])==(key,src,i)
            data["checks"].extend(read(path/"checks.csv",check["checks"]))
    assert len(data["checks"])==len(data["evidence"])==320
    assert sum(int(x["points"])for x in data["checks"])==34318*320
    return data


def collect(home,keys):
    out=defaultdict(list)
    for i,(t,g,rate)in enumerate(st.JOBS):
        folder=home/st.ROOT/str(i)
        proof=ar.get(folder/"proof.json")
        assert proof["seed"]==st.SEED and proof["draws"]==st.DRAWS
        assert proof["slot"]==i and proof["keys"]==keys
        assert proof["context"]==dict(clock=t,gap=g,rate=rate)
        for k,sha in proof["files"].items():
            view,part=Path(k).stem.split("_")
            assert view in st.METHODS
            if part=="joint":label=f"pairs_{t}_{g}_{rate}"
            elif part=="ranks" and view not in st.VIEWS:label="layouts_"+rate
            else:label=part
            out[label].extend(read(folder/k,sha))
    out["short"]=[x for x in out["effects"]if x["view"]in st.VIEWS]
    return out


def aggregate(rows,keys):
    groups=defaultdict(list)
    keys=keys.split()
    for r in rows:
        groups[tuple(r[k]for k in keys)].append(r)
    out=[]
    for key,group in groups.items():
        assert len(group)==8 and len({r["slot"]for r in group})==8
        row=dict(zip(keys,key))
        for name in group[0]:
            if name in keys or name=="slot":continue
            z=[float(r[name])for r in group if r[name]!=""]
            row[name]=float(np.mean(z))if z else ""
        out.append(row)
    return out


def decision(totals,out):
    # Point checks on each foil recording plus the joint family.
    items=[]
    def add(t,g,rate,section,panel,stage,name,value,limit,ok):
        items.append(dict(clock=t,gap=g,rate=rate,section=section,panel=panel,stage=stage,
                       criterion=name,value=value,bound=limit,passed=int(ok)))
    lookup={(r["clock"],int(r["gap"]),r["rate"],r["panel"],r["view"],r["reference"]):r
            for r in out["short"]}
    for t,g,rate in st.JOBS:
        at=(t,g,rate)
        def check(panel,stage,k,section,which="low",full=True):
            r=lookup[(*at,panel,stage,k)]
            x=float(r[which])
            add(*at,section,panel,stage,k+"_"+which,x,0.,x>0.)
            if full:
                high=float(r["ratio_high"])
                add(*at,section,panel,stage,k+"_ratio_high",high,1.01,high<=1.01)
        for stage in st.VIEWS:
            for ref in ("Envelope","Paired"):
                for panel in st.PANEL[:3]:check(panel,stage,ref,"primary")
                for panel in st.PANEL[3:]:check(panel,stage,ref,"case","gain",False)
            for ref in ("Single","PairedSingle"):check("Mean",stage,ref,"primary")
        for panel in st.PANEL[:3]:
            for ref in ("Uniform","Matched","WithinHole","Fixed"):
                check(panel,"decision",ref,"placement","low",False)
            for ref in ("H73Gain","H73NoRecord","H73NoLaw","CheckDirect","CheckNoWitness",
                        "PermitGain","EvidenceGain"):
                check(panel,"paid",ref,"mechanism","low",False)
            for ref in ("TotalRisk","KnownLaw","PilotOnly","H73Experiment"):
                check(panel,"decision",ref,"mechanism","low",False)
        for panel in st.PHYSICAL:
            v=[r for r in totals if r["clock"]==t and int(r["gap"])==g
               and (int(r["stride"])==1)==(rate==st.LEVEL[0])
               and r["record"].startswith(panel)and r["reference"]=="Zero"]
            def cost(c):
                z=[r["accept_cost"]for r in v if float(r["coverage"])==c]
                assert len(z)==(1 if panel=="Guided"else 4)
                return float(np.mean(z))if all(x!=""for x in z)else None
            a,b=cost(.5),cost(1.)
            x=b-a if a is not None and b is not None else ""
            add(*at,"coverage",panel,"paid","select_50",x,0.,x!=""and x>0.)
    return items


def combine(home,keys):
    assert len(keys)==3
    dbook,costs,reg=totals(home,keys)
    data=collect(home,keys)
    data.update(audit_rows(home,keys))
    data.update(book=dbook,compute=costs)
    data["mean_evidence"]=aggregate(data["evidence"],"clock record stride gap")
    data["mean_calibration"]=aggregate(data["calibration"],"clock record stride gap reference coverage")
    criteria=decision(data["mean_calibration"],data)
    data["criteria"]=criteria
    root=home/ROOT
    summary=dict(registered=reg,readers=len(d.READERS),deterministic=len(d.ACTIONS),
              clocks=TICKS,draws=st.DRAWS,seed=st.SEED,checks=len(data["checks"]),
              crosschecked=sum(int(r["points"])for r in data["checks"]),
              absolute_failures=sum(int(r["absolute_ok"])==0 for r in data["checks"]),
              largest_error=max(float(r["max_score"])for r in data["checks"]),
              largest_unit=max(float(r["max_unit"])for r in data["checks"]),
              largest_relative=max(float(r["relative"])for r in data["checks"]),
              fits=[len(weights(home,i)[1])for i in SLOTS],tests={})
    for t,g,rate in st.JOBS:
        check=[r for r in criteria if (r["clock"],r["gap"],r["rate"])==(t,g,rate)]
        summary["tests"][f"{t}_{g}_{rate}"]=dict(conditions=len(check),passed=sum(x["passed"]for x in check),
           each={sec:sum(q["passed"]for q in check if q["section"]==sec)
                 for sec in sorted({x["section"]for x in check})})
    primary=[q for q in criteria if (q["gap"],q["rate"])==PRIMARY]
    assert len(primary)>0
    summary["pass"]=bool(all(q["passed"]for q in primary)and summary["absolute_failures"]==0)
    # Retain each loss and all resampling results. Split files for review.
    for key,rows in data.items():
        print(key,len(rows),flush=True)
        table(root/(key+".csv"),rows)
    ar.put(root/"outcome.json",summary)
    # Avoid a single large relay transfer. Keep a separate signed manifest
    # for each clock and for the compact analysis tables.
    groups={"results73_":[],"pairs73fixed_":[],"pairs73time_":[]}
    for k in sorted(data):
        group="pairs73"+k.split("_")[1]+"_" if k.startswith("pairs_")else "results73_"
        groups[group].append(k+".csv")
    groups["results73_"].append("outcome.json")
    for prefix,files in groups.items():
        dst=root/prefix.rstrip("_")
        for name in files:
            ar.write(dst/name,(root/name).read_bytes())
        archive(home,dst,files,prefix)
    print("primary",summary["pass"],"checks",summary["crosschecked"],flush=True)


if __name__=="__main__":
    path,*keys=sys.argv[1:]
    combine(Path(path),keys)
