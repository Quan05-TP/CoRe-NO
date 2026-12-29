"""Compile checksummed, seed-paired tables. Only run in the scoring environment."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from . import archive as ar
from .horizon_stats import (CLOCKS,SETS,VIEWS,FAMILIES,PANELS,SPLIT,SEAL,LOCK,
                 PRNG,DRAWS,PICKS,READERS,POLICIES,CHOICES,NAMES,GAPS,load,rows)


def table(folder,key,sha=None):
    f=folder/(key+".csv")
    if sha is not None:assert ar.stamp(f)==sha
    with f.open(newline="")as stream:return list(csv.DictReader(stream))


def grouped(data,columns):
    parts=defaultdict(list)
    for a in data:parts[tuple(a[k]for k in columns)].append(a)
    return [(dict(zip(columns,idx)),parts[idx])for idx in sorted(parts)]


def mean(part,keys):
    return {k:np.mean([float(a[k])for a in part])for k in keys}


def coverage(values):
    for label,part in grouped(values,("panel","tick","gap","consumer","risk","coverage")):
        assert len(part)==8 and len(set(x["slot"]for x in part))==8
        v=mean(part,("forecast","rank","error","signal","retained","beat_zero","zero"))
        assert v["signal"]>0
        yield dict(**label,**v,relative=v["error"]/v["signal"])


def counts(values):
    for label,part in grouped(values,("panel","tick","gap","pitch","decision")):
        assert len(part)==8 and len(set(x["slot"]for x in part))==8
        v=mean(part,("windows","spatial","full")+NAMES)
        assert sum(v[n]for n in NAMES)==v["windows"]
        yield dict(**label,**v)


def ratios(y2,p2,d,error,ref):
    # Post-hoc scalar reductions apply to a squared-error diagnostic ONLY.
    assert y2>0 and ref>0
    fit=d/p2 if p2>0 else 0.
    cosine=d/(p2*y2)**.5 if p2>0 else 0.
    return dict(first=error/ref,amplitude=(p2/y2)**.5,cosine=cosine,
                sse=(y2+p2-2*d)/y2,scalar=fit,best_sse=1.-cosine**2)


def geometry(a,p,tick,methods=READERS,picks=PICKS):
    for j,gap in enumerate(GAPS):
        for scale in [0]+sorted(set(a["scale"].tolist())):
            ix=np.flatnonzero(a["scale"]==scale)if scale else np.arange(len(a["scale"]))
            den=a["target"][ix].sum(0)
            assert den.min()>0
            err=np.take(a["reader"][:,j],ix,axis=1).mean(0).sum(0)/den
            v=np.take(a["projection"][:,j],ix,axis=1).mean(0).sum(0)
            for k,policy in enumerate(picks):
                for i,name in enumerate(methods):
                    yield dict(panel=p,tick=tick,gap=gap,pitch=scale,consumer=policy,reader=name,
                             windows=len(ix),spatial=err[k,i,0],full=err[k,i,1],**ratios(*v[k,i]))


def gate(data,policy="Matched",families=FAMILIES):
    bykey={(v["panel"],v["reference"]):v for v in data}
    def passed(v):return float(v["lo_pc"])>0 and int(v["wins"])>=6 and float(v["hi_full"])<=1.01
    f=[bykey[p,"Envelope"]for p in families]
    z=bykey["Macro","Envelope"]
    result=dict(global_pass=passed(z),positive=all(float(a["gain_pc"])>0 for a in f),
                families_with_support=[a["panel"]for a in f if passed(a)],
                matched_pass=policy is None or float(bykey["Macro",policy]["lo_pc"])>0)
    result["pass"]=bool(result["global_pass"]and result["positive"]and result["matched_pass"]
                        and len(result["families_with_support"])>=2)
    return result


def combine(data,eligible,views=VIEWS,families=FAMILIES):
    verdict={}
    for view in views:
        d=[a for a in data if a["cluster"]=="file"and a["subset"]=="gap14"and a["view"]==view]
        v={t:gate([b for b in d if b["tick"]==t],"Matched"if view=="decision"else None,families)
           for t in CLOCKS}
        stable=set.intersection(*(set(a["families_with_support"])for a in v.values()))
        verdict[view]=dict(both=all(q["pass"]for q in v.values())and len(stable)>=2,
                           clocks=v,stable=sorted(stable))
    return dict(eligible=eligible,tests=verdict,success=eligible and all(q["both"]for q in verdict.values()))


def shared(score,views=VIEWS,readers=READERS,policies=POLICIES):
    for label,t in grouped(score,("tick","subset","view","panel")):
        names=policies[:-1]if label["view"]=="decision"else readers
        m={x["method"]:x for x in t}
        a=m[names[0]]
        best=min((m[n]for n in names[1:]),key=lambda x:float(x["spatial"]))
        yield dict(**label,method=names[0],rank=a["rank"],total=len(names),
            spatial=a["spatial"],full=a["full"],best=best["method"],alternative=best["spatial"],
            gain_pc=100.*(1.-float(a["spatial"])/float(best["spatial"])))


def development(root):
    a=root/"rimout53a"
    b=root/"apertureout53a"
    m=ar.get(a/"run.json")
    assert m["hardware"]=="A800" and len(ar.get(a/"learned.json")["runs"])==32
    assert len(ar.get(b/"readers.json")["runs"])==64
    for name,key in m["files"].items():assert ar.stamp(a/name)==key
    for study,folder,file,cols in (("rim",a,"learned",("layout","stride")),
                                    ("aperture",b,"readers",("purchase",))):
        x=table(folder,file)
        for lvl in ((),cols):
            for label,part in grouped(x,("reader","clock","gap")+lvl):
                panels={a["panel"]for a in part}
                seeds={a["seed"]for a in part}
                size=len(part)//len(seeds)//len(panels)
                assert len(panels)==4 and all(len(b)==size for _,b in grouped(part,("panel","seed")))
                yield dict(study=study,reader=label["reader"],tick=label["clock"],gap=label["gap"],
                           layout=label.get("purchase",label.get("layout","all")),stride=label.get("stride",""),
                           seeds=len(seeds),**mean(part,("spatial","full","first","cosine","amplitude")))


def run(root,out,*,tag="53a",seal=SEAL,split=SPLIT,lock=LOCK,seed=PRNG,
        methods=READERS,picks=PICKS,policies=POLICIES,panels=PANELS,
        families=FAMILIES,expected=256,include_dev=True,public_groups=None):
    r=root/("reduce"+tag)
    d=root/("risk"+tag)
    m=root/("split"+tag)/"manifest.json"
    assert ar.stamp(m)==split
    meta=ar.get(m)
    assert ar.stamp(root/("fore"+tag)/"sealed.json")==seal
    assert ar.stamp(root/("orders"+tag)/"locked.json")==lock
    ledgers=[]
    scores=[]
    checks=[]
    for i in range(8):
        f=d/str(i)
        z=ar.get(f/"ledger.json")
        assert (z["clock"],z["tag"],z["draws"],z["seed"],z["seal"])==(
                 CLOCKS[i//4],SETS[i%4],DRAWS,seed,seal)
        ledgers.append(z)
        scores.extend(table(f,"scores",z["scores"]))
        checks.extend(table(f,"comparisons",z["comparisons"]))
    cov=[]
    freq=[]
    modes=[]
    for t in CLOCKS:
        for k in range(8):
            f=r/t/str(k)
            entry=ar.get(f/"unit.json")
            cov.extend(table(f,"coverage",entry["coverage"]))
            freq.extend(table(f,"counts",entry["counts"]))
        for p in panels:
            values,proof=load(r,p,t,seal,policies)
            assert all(v["slots"][p]==proof for v in ledgers if v["clock"]==t)
            modes.extend(geometry(values,p,t,methods,picks))
            print(t,p,len(modes),flush=True)
            del values
    cost=table(root/("orders"+tag),"costs",ar.get(root/("orders"+tag)/"locked.json")["training"])
    assert len(cost)==expected
    totals=[]
    for label,part in grouped(cost,("stage","reader_tick","method")):
        assert len(part)==8
        totals.append(dict(**label,runs=len(part),
                 **mean(part,("params","time_updates","time_seconds","fixed_updates",
                              "fixed_seconds","path_seconds","trial_seconds"))))
    report=dict(geometry=modes,coverage=list(coverage(cov)),counts=list(counts(freq)),
                shared=list(shared(scores,readers=methods,policies=policies)),costs=totals)
    if include_dev:report["development"]=list(development(root))
    for k,v in report.items():rows(out/(k+".csv"),v)
    verdict=combine(checks,meta["eligible"],families=families)
    if public_groups is not None:
        assert set(public_groups).issubset(families)
        for test in verdict["tests"].values():
            test["stable_public"]=sorted(set(test["stable"]).intersection(public_groups))
            test["both"]=test["both"]and len(test["stable_public"])>=2
        verdict["success"]=verdict["eligible"]and all(v["both"]for v in verdict["tests"].values())
    files={k:ar.stamp(out/(k+".csv"))for k in report}
    ar.put(out/"decision.json",dict(**verdict,files=files,seal=seal,split=split,lock=lock,
                     tests_used=[ar.stamp(d/str(i)/"ledger.json")for i in range(8)]))
    print("end",verdict["success"],ar.stamp(out/"decision.json"),flush=True)


if __name__=="__main__":run(*map(Path,sys.argv[1:]))
