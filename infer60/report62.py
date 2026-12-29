"""Collect source and held-out evidence after the transfer seal."""
from pathlib import Path
import csv,sys,io,zipfile,itertools
from collections import defaultdict
import numpy as np
from .report import read,aggregate
from .ledger62 import (ar,table,split,sealed,REGISTER,SPLIT,FORE,CHOICE,RED,STATS,REPORT,SLOTS,
                     TRAINED,PRIMARY,POLICY,MODEL,STRATEGY,EXPANDED,COUNTS,UNITS,TICKS,PANELS,
                     PRIOR,ACQ,ARMS,PREVIOUS)
from .inference62 import MACRO,CONDITIONS,DRAWS,PRNG,VIEWS,groups,names,speed
from .probe62 import PROBES
from .verify62 import compare,JOB

MAJOR=("paid","decision","joint")
READ=("Envelope","Single","Gradient","AKR","Trace","Earlier","Previous","Established",
      "Analytic","Latency","Ablations","OneSweep","NoAtom","NoAnchor","Boundary",
      "Independent","OneScale","WithoutCheck","OnlyBase","OnlyLaw","NoRegret","ExactH53",
      "Resolve","SelfScale","Zero")
PLAN=("Envelope","Single","Fixed","Matched","Analytic","Learned","Previous","Ablations",
      "OldPlans","Uniform","Neutral","Back","MinUpper","Tangent","Win","Old_Tangent")
BOTH=("Envelope","Single","BothDifferent","OtherReader","OtherPlan","Earlier","Previous",
      "AllFixed","Witness+Back","OneSweep+Old","Gradient+Back","Boundary+MinUpper",
      "Resolve+Old_Tangent","NoAnchor+Back","AKR+Back","Trace+Back")


def collect(home,dst,key):
    d,lock=sealed(home,key)
    reg=split(home)
    for name,path,h in (("proof/split.json",home/SPLIT/"manifest.json",REGISTER),
              ("proof/lock.json",home/CHOICE/"lock.json",d["lock"]),
              ("proof/sealed.json",home/FORE/"sealed.json",key),
              ("budget.csv",home/CHOICE/"budget.csv",lock["budget"]),
              ("latency.csv",home/FORE/"latency.csv",d["time"])):
        assert ar.stamp(path)==h
        ar.write(dst/name,path.read_bytes())
    timing=[r for k,v in lock["tickets"].items() for r in v["timing"]]
    table(dst/"decisions.csv",timing)
    fast,costs=speed(home,key)
    table(dst/"speed.csv",[dict(reader=k,microseconds=1.e6*v,in_fast=k in fast)
                            for k,v in sorted(costs.items(),key=lambda z:z[1])])
    joined=defaultdict(list)
    evidence={}
    for slot in SLOTS:
        folder=home/STATS/str(slot)
        doc=ar.get(folder/"proof.json")
        assert doc["slot"]==slot and doc["seal"]==key and doc["clock"]==TICKS[slot//4]
        assert tuple(doc["fast"])==fast and doc["speed"]==costs
        for file,h in doc["ledger"].items():
            view,kind=file[:-4].rsplit("_",1)
            assert view in VIEWS and kind in ("ranks","effects","seeds","influence")
            for row in read(folder/file,h):
                assert row["view"]==view and row["clock"]==doc["clock"]
                joined[kind].append(row)
        loc=home/RED/str(slot)
        a=ar.get(loc/"proof.json")
        assert a["slot"]==slot and a["seal"]==key
        for name,h in a["extras"].items():
            joined[name].extend(read(loc/(name+".csv"),h))
        evidence[str(slot)]=dict(score=a,statistics=doc)
    ar.put(dst/"proof"/"ledger.json",evidence)
    for kind,extra in (("ranks",("method",)),("effects",("reference",)),
              ("seeds",("reference","seed")),("influence",("deleted",))):
        rows=joined[kind]
        fields=("view","panel","clock")+extra
        keys={tuple(q[k]for k in fields)for q in rows}
        assert len(rows)==len(keys)
        if kind=="influence":
            assert len(rows)==sum(UNITS.values())*3*2
        if kind in ("ranks","effects"):
            assert keys=={(v,p,t,s)for v in VIEWS for p in CONDITIONS for t in TICKS
                         for s in (names(v)if kind=="ranks"else (*groups(v,fast),"Single"))}
        table(dst/(kind+".csv"),rows)
    table(dst/"details.csv",joined["diagnostics"])
    for k,labels in (("diagnostics",("clock","panel")),("actions",("clock","panel","rule")),
                     ("strata",("clock","panel","field","value","method"))):
        data=list(aggregate(joined[k],labels))
        assert all(r["entries"]==8 for r in data)
        table(dst/(k+".csv"),data)
    table(dst/"bins.csv",joined["bins"])
    return joined


def assess(data):
    by={(r["panel"],r["view"],r["clock"],r["reference"]):r for r in data["effects"]}
    positions={(r["panel"],r["view"],r["clock"]):int(r["rank"])for r in data["ranks"]
               if r["method"]==names(r["view"])[0]}
    summary={}
    brief=[]
    for area,panels in MACRO.items():
        tests={}
        for v,references in zip(MAJOR,(READ,PLAN,BOTH)):
            positive=[p for p in panels if all(float(by[p,v,t,"Envelope"]["low_sim"])>0 for t in TICKS)]
            floors=[]
            for t in TICKS:
                q=by[area,v,t,"Envelope"]
                floors.append(all(float(by[area,v,t,label]["low"])>0. and
                        float(by[area,v,t,label]["ratio_high"])<=1.01 for label in ("Envelope","Single")))
                for label in references:
                    r=by[area,v,t,label]
                    brief.append(dict(**r,rank=positions[area,v,t]))
                print(area,t,v,positions[area,v,t],*[round(float(q[k]),6)
                    for k in ("center","other","gain","low","high","ratio_high")],flush=True)
            tests[v]=dict(macro=all(floors),confirmed=positive,pass_all=all(floors)and len(positive)>=2,
                wins={t:[p for p in panels if float(by[p,v,t,"Envelope"]["gain"])>0.]for t in TICKS})
        summary[area]=dict(tests=tests,all_tests=all(v["pass_all"]for v in tests.values()))
    return dict(primary=summary["Volume"]["all_tests"],
              broad=all(summary[x]["all_tests"]for x in ("Volume","Five")),
              prng=PRNG,draws=DRAWS,checks=summary),brief


def probes(home,dst):
    for name,labels in (("challenge",("tag","gap","clock","method","kind","view","policy")),
                  ("history",("panel","gap","clock","method","policy"))):
        rows=[]
        for i in SLOTS:
            f=home/PROBES/f"{name}{i}.csv"
            info=ar.get(f.with_suffix(".json"))
            items=list(read(f,info["sha"]))
            assert info["slot"]==i and info["count"]==len(items)
            rows.extend(items)
        values=list(aggregate(rows,labels))
        assert all(r["entries"]==8 for r in values)
        if name=="challenge":
            for r in values:
                if r["kind"]=="silent":
                    assert r["risk"]>=1.-1.e-5 and r["sensitivity"]<2.e-5
        table(dst/(name+".csv"),values)


def archive(home,dst):
    allowed=("proof/split.json","proof/lock.json","proof/sealed.json","proof/ledger.json",
        "budget.csv","latency.csv","decisions.csv","speed.csv","effects.csv","ranks.csv",
        "seeds.csv","influence.csv","details.csv","diagnostics.csv","actions.csv","bins.csv",
        "strata.csv","confirmation.csv","history.csv","challenge.csv","outcome.json","brief.csv")
    stamps={}
    for name in allowed:
        path=dst/name
        assert 0<path.stat().st_size<25_000_000
        stamps[name]=ar.stamp(path)
    ar.put(dst/"manifest.json",dict(sha256=stamps))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for k in sorted((*allowed,"manifest.json")):
            z.writestr(zipfile.ZipInfo(k),(dst/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    out=home/("results62_"+h[:12]+".zip")
    ar.write(out,buf.getvalue())
    print("archive",out.name,len(buf.getvalue()),h,flush=True)


def build(home,key):
    dst=home/REPORT
    data=collect(home,dst,key)
    results,brief=assess(data)
    ar.put(dst/"outcome.json",results)
    table(dst/"brief.csv",brief)
    print("success",results["primary"],results["broad"],flush=True)
    probes(home,dst)
    compare(home,key)
    ar.write(dst/"confirmation.csv",(home/JOB/"confirmation.csv").read_bytes())
    archive(home,dst)


if __name__=="__main__":build(Path(sys.argv[1]),sys.argv[2])
