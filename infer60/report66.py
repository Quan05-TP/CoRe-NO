"""Publish summary statistics and checks only. CSV rows identify endpoint, panel and budget."""
from pathlib import Path
from collections import defaultdict
import sys,io,zipfile
import numpy as np
from .ledger66 import (ar,table,sealed,split,REGISTER,SPLIT,ORD,FORE,RED,INDEPENDENT,STATS,REPORT,
            MODEL,STRATEGY,EXPANDED,SEEDS,SLOTS,TICKS,GAPS,NAMES,PANELS,UNITS,NATURAL,PRIMARY,POLICY)
from .statistics66 import (names,groups,cost_grid,CONDITIONS,DRAWS,PRNG,VIEWS,ALL,BENCH,MACRO)
from .report import read,aggregate
from .audit66 import TOL

BRIEF=dict(paid=("Envelope","Single","MatchedTraining","Earlier","Latency","Analytic","Ablations",*BENCH),
  decision=("Envelope","Single","Matched","Analytic","Fixed","Learned","Controls","Feasible",
              "Uniform","Source","Back","Even","Long","Win","Regret","Tangent","LayerValue","NoAddress","CoverageOnly","Diameter","MinUpper","Hindsight"),
  joint=("Envelope","Single","MatchedTraining","BothDifferent","Latency","Prior","AllFixed",
         "Gradient+Back","WaveSet+Diameter","Trace+Back","ProfileMedian+LayerValue","AKR+Back","NoCarrier+Diameter"))


def collect(home,dst,key):
    doc,lock=sealed(home,key)
    split(home)
    cost=cost_grid(home,key)
    def copy(source,name,sha):
        assert ar.stamp(source)==sha
        ar.write(dst/name,source.read_bytes())
    copy(home/SPLIT/"manifest.json","proof/split.json",REGISTER)
    copy(home/ORD/"locked.json","proof/lock.json",doc["lock"])
    copy(home/FORE/"sealed.json","proof/sealed.json",key)
    for f,h in lock["tables"].items():copy(home/ORD/f,f,h)
    copy(home/FORE/"latency.csv","latency.csv",doc["time"])
    table(dst/"speed.csv",[dict(stage=kind,name=name,us=us)
          for kind in ("read","choose")for name,us in cost[kind].items()])
    joined=defaultdict(list)
    checks=[]
    paths=[]
    proofs=[ar.stamp(home/RED/str(s)/"proof.json")for s in SLOTS]
    for slot in SLOTS:
        audit=home/INDEPENDENT/(str(slot)+".json")
        test=ar.get(audit)
        assert test["slot"]==slot and test["seal"]==key and test["proof"]==proofs[slot]
        assert test["maximum"]<TOL and test["points"]==len(GAPS)*len(TICKS)*len(PANELS)*(len(ALL)+len(EXPANDED))
        checks.append(test)
        joined["confirmation"].extend(read(audit.with_suffix(".csv"),test["sha"]))
        base=home/RED/str(slot)
        proof=ar.get(base/"proof.json")
        assert proof["slot"]==slot and proof["seal"]==key
        for k,h in proof["extras"].items():joined[k].extend(read(base/(k+".csv"),h))
        here=home/STATS/str(slot)
        z=ar.get(here/"proof.json")
        assert z["seal"]==key and z["slot"]==slot and z["inputs"]==proofs
        assert z["cost"]==cost and (z["draws"],z["prng"])==(DRAWS,PRNG)
        paths.append(z)
        for f,h in z["files"].items():
            view,k=f.removesuffix(".csv").split("_")
            assert k in ("ranks","effects","seeds","influence")and view in z["views"]
            for r in read(here/f,h):
                assert r["view"]==view and int(r["gap"])==z["gap"]and r["clock"]==z["clock"]
                joined[k].append(r)
    ar.put(dst/"proof"/"ledger.json",dict(inputs=proofs,tests=checks,statistics=paths))
    assert len(joined["confirmation"])==96
    assert sum(int(r["points"])for r in joined["confirmation"])==96*(len(ALL)+len(EXPANDED))
    for kind,extra in (("ranks",("method",)),("effects",("reference",)),
                       ("seeds",("reference","seed")),("influence",("deleted",))):
        data=joined[kind]
        fields=("gap","view","panel","clock")+extra
        keys={tuple(q[k]for k in fields)for q in data}
        assert len(keys)==len(data)
        if kind in ("ranks","effects"):
            assert keys=={(str(g),v,p,t,k)for g in GAPS for v in (*VIEWS,*NAMES)for p in CONDITIONS
                         for t in TICKS for k in (names(v)if kind=="ranks"else (*groups(v,cost),"Single"))}
        if kind=="influence":assert len(keys)==sum(UNITS.values())*len(GAPS)*len(TICKS)*len(VIEWS)
        if kind=="seeds":assert len(keys)==len(SEEDS)*len(GAPS)*len(TICKS)*len(CONDITIONS)*sum(
                            len(groups(v,cost))+1 for v in VIEWS)
        table(dst/(kind+".csv"),data)
    table(dst/"confirmation.csv",joined["confirmation"])
    table(dst/"raw_diagnostics.csv",joined["diagnostics"])
    for k,fields in (("diagnostics",()),("bins",("feature","interval")),("plans",("policy",)),
                     ("strata",("end","model"))):
        values=list(aggregate(joined[k],("gap","clock","panel",*fields)))
        assert all(q["entries"]==8 for q in values)
        table(dst/(k+".csv"),values)
    return joined


def assess(joined):
    corr={(int(r["gap"]),r["view"],r["panel"],r["clock"],r["reference"]):r for r in joined["effects"]}
    position={(int(r["gap"]),r["view"],r["panel"],r["clock"]):int(r["rank"])for r in joined["ranks"]
              if r["method"]==names(r["view"])[0]}
    summary={}
    brief=[]
    for g in GAPS:
        result={}
        for v in VIEWS:
            supported=[p for p in NATURAL if all(float(corr[g,v,p,t,"Envelope"]["low_sim"])>0. for t in TICKS)]
            gates=[]
            for t in TICKS:
                q=corr[g,v,"Three",t,"Envelope"]
                matched=("Matched","Learned","Fixed")if v=="decision"else ()
                gates.append(all(float(corr[g,v,"Three",t,ref]["low"])>0.
                              and float(corr[g,v,"Three",t,ref]["ratio_high"])<=1.01
                              for ref in ("Envelope","Single",*matched)))
                for p in CONDITIONS:
                    for ref in BRIEF[v]:
                        key=(g,v,p,t,ref)
                        if ref=="Latency"and key not in corr:continue
                        brief.append(dict(**corr[key],rank=position[g,v,p,t]))
                print("result",g,t,v,position[g,v,"Three",t],*[round(float(q[k]),7)
                  for k in ("center","other","gain","low","high","ratio_high")],supported,flush=True)
            result[v]=dict(macro=all(gates),simultaneous=supported,pass_all=all(gates)and len(supported)>=2,
                 point_wins={t:[p for p in NATURAL if float(corr[g,v,p,t,"Envelope"]["gain"])>0.]for t in TICKS})
        summary[str(g)]=dict(views=result,passed=all(q["pass_all"]for q in result.values()))
    return dict(primary=summary["14"]["passed"],supporting=summary["4"]["passed"],
             prng=PRNG,draws=DRAWS,gaps=summary),brief

def archive(home,dst):
    expected=("proof/split.json","proof/lock.json","proof/sealed.json","proof/ledger.json",
        "costs.csv","source.csv","policy.csv","speed.csv","latency.csv","effects.csv",
        "ranks.csv","seeds.csv","influence.csv","raw_diagnostics.csv","diagnostics.csv",
        "plans.csv","strata.csv","bins.csv","confirmation.csv","outcome.json","brief.csv")
    values={}
    for name in expected:
        f=dst/name
        assert 0<f.stat().st_size<25000000
        values[name]=ar.stamp(f)
    ar.put(dst/"manifest.json",dict(sha256=values))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for k in sorted((*expected,"manifest.json")):
            z.writestr(zipfile.ZipInfo(k),(dst/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    out=home/("results66_"+h[:12]+".zip")
    ar.write(out,buf.getvalue())
    print("archive",out.name,len(buf.getvalue()),h,flush=True)


def run(home,key):
    dst=home/REPORT
    data=collect(home,dst,key)
    outcome,brief=assess(data)
    ar.put(dst/"outcome.json",outcome)
    table(dst/"brief.csv",brief)
    print("checks",sum(int(r["points"])for r in data["confirmation"]),
          max(float(r["max_score"])for r in data["confirmation"]),
          ar.stamp(dst/"confirmation.csv"),flush=True)
    print("success",outcome["primary"],outcome["supporting"],flush=True)
    archive(home,dst)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
