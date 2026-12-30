"""Verified release of H68 summaries only."""
from pathlib import Path
from collections import defaultdict
import sys,io,zipfile
import numpy as np
from .ledger68 import (ar,table,sealed,split,REGISTER,SPLIT,ORD,FORE,RED,INDEPENDENT,STATS,REPORT,
           SEEDS,SLOTS,TICKS,GAPS,NAMES,PANELS,HISTORY,MAIN,PRIMARY,POLICY,RUNS)
from .statistics68 import (names,groups,cost_grid,CONDITIONS,DRAWS,PRNG,VIEWS,MACRO,CLUSTERS,JOBS)
from .report import read
from .audit68 import TOL
from .reduce68 import books,TRACKS,PACK,PAST,TAIL,COMMON

BRIEF=dict(paid=("Envelope","Single","MatchedTraining","Earlier","Latency","Analytic","Ablations",
              "AdaptedAnchors","AllHistory","SupportBank","PacketOnly","GuardGradient","GuardTrace",
              "GuardAKR","ScreenTrace","ScreenAKR","ScreenGradient","ScreenMeanShell",
              "Guarded","NoTransferCheck","NoShift","NoAngleCheck","NoScaleCheck","OnlyCheck","Unscreened",
              "WorstMap","MeanMap","BrokenPairs","NoScoreLoss","RadialScore","NoHistory","NoPairing","NoTemporal","NoLocation","CVRidge","CVKernel",
              "CVAll","Stack","DirectOnly","Average","CrossFace","TimeStack",*COMMON),
  decision=("Envelope","Single","Matched","Analytic","Fixed","Learned","Controls","Feasible",
           "Uniform","Source","Back","Even","Long","Win","Regret","Tangent","LayerValue","Intercept",
           "JointGain","WithinGain","AllGain","NoProject","WithinOnly","HistoryFixed","Shuffled",
           "ProxyRidge","MarginalValue","Hindsight","NoTypes","NoPilotTime","BayesValue","FullShift",
           "NoDesignCheck","BrokenPolicy","NoShiftValue","NoPriorValue","MeanValue","WorstValue",
           "FixedProxy","MeanMapChoice","WorstMapChoice","OptimisticMap","RegimeValue","Benefit"),
  joint=("Envelope","Single","MatchedTraining","BothDifferent","Latency","Prior","AllFixed",
           "BankAlternatives","PacketAlternatives","Gradient+Back","Trace+Back","AKR+Back",
           "ProfileMedian+LayerValue","Interleave+Intercept","GuardGradient+HistoryFixed","CrossFace+MarginalValue",
           "MeanShell+Back","WorstMap+WorstMapChoice","MeanMap+MeanMapChoice","ScreenMeanShell+ScreenValue",
           "Guarded+Benefit","ScoreField+RegimeValue"))


def average(rows,by):
    d=defaultdict(list)
    for v in rows:d[tuple(v[k] for k in by)].append(v)
    for z,b in d.items():
        assert len(b)==8 and {int(q["slot"])for q in b}==set(SLOTS)
        rec=dict(zip(by,z))
        for k in b[0]:
            if k in by or k=="slot":continue
            vals=[q[k]for q in b]
            rec[k]="" if "" in vals else np.mean([float(e)for e in vals])
        yield dict(rec,entries=len(b))


def points(track):return len(names("joint",track))+len(names("decision",track))


def coverage(z,speed,rows):
    track=z["track"]
    panels=CONDITIONS
    g=z["gap"]
    for kind,items in rows.items():
        fields=("view","panel")
        fields+=dict(ranks=("method",),effects=("reference","cluster"),
                     seeds=("reference","seed"),influence=("deleted","cluster"))[kind]
        keys={tuple(r[k] for k in fields)for r in items}
        assert len(keys)==len(items)
        for r in items:
            assert r["track"]==track and r["clock"]==z["clock"]
            assert int(r["gap"])==g
        if kind=="influence":
            expected={(view,p,str(i),u)for view in VIEWS for p in PANELS
                       for u,c in (("Seed",RUNS[p]),("Parameter",{"Cavity":10,"Shock":2}.get(p,0)))
                       for i in range(c)}
            assert keys==expected
            continue
        n=0
        for v in z["views"]:
            if kind=="seeds"and v not in VIEWS:continue
            options=names(v,track) if kind=="ranks" else (*groups(v,track,speed),"Single")
            extras=[()]if kind=="ranks"else [(str(q),)for q in SEEDS]if kind=="seeds"else [("Seed",)]
            for p in panels:
                tail=extras+([("Parameter",)]if kind=="effects" and p in ("Cavity",*MACRO)else [])
                assert all((v,p,k,*e)in keys for k in options for e in tail)
                n+=len(options)*len(tail)
        assert n==len(keys)


def collect(home,dst,key):
    doc,lock=sealed(home,key)
    split(home)
    speed=cost_grid(home,key)
    def copy(source,name,sha):
        assert ar.stamp(source)==sha
        ar.write(dst/name,source.read_bytes())
    copy(home/SPLIT/"manifest.json","proof/split.json",REGISTER)
    copy(home/ORD/"locked.json","proof/lock.json",doc["lock"])
    copy(home/FORE/"sealed.json","proof/sealed.json",key)
    for f,h in lock["tables"].items():copy(home/ORD/f,f,h)
    copy(home/FORE/"latency.csv","latency.csv",doc["time"])
    copy(home/FORE/"adaptation.csv","adaptation.csv",doc["adapt"])
    table(dst/"speed.csv",[dict(stage=kind,name=name,us=us)
          for kind in ("read","choose")for name,us in speed[kind].items()])
    joined=defaultdict(list)
    tests=[]
    paths=[]
    proofs=[ar.stamp(home/RED/str(s)/"proof.json")for s in SLOTS]
    per=12*points(PACK)+12*points(PAST)
    for slot in SLOTS:
        audit=home/INDEPENDENT/(str(slot)+".json")
        test=ar.get(audit)
        assert test["slot"]==slot and test["seal"]==key and test["proof"]==proofs[slot]
        assert test["maximum"]<TOL and test["points"]==per
        tests.append(test)
        joined["confirmation"].extend(read(audit.with_suffix(".csv"),test["sha"]))
        base=home/RED/str(slot)
        proof=ar.get(base/"proof.json")
        assert proof["slot"]==slot and proof["seal"]==key
        for k,h in proof["extras"].items():joined[k].extend(read(base/(k+".csv"),h))
        here=home/STATS/str(slot)
        z=ar.get(here/"proof.json")
        assert z["seal"]==key and z["slot"]==slot and z["inputs"]==proofs
        assert (z["track"],z["clock"],z["gap"])==JOBS[slot]
        assert z["cost"]==speed and (z["draws"],z["prng"])==(DRAWS,PRNG)
        paths.append(z)
        parts=defaultdict(list)
        for f,h in z["files"].items():
            view,k=f.removesuffix(".csv").split("_")
            assert k in ("ranks","effects","seeds","influence")and view in z["views"]
            for r in read(here/f,h):
                assert r["view"]==view
                parts[k].append(r)
        assert set(parts)=={"ranks","effects","seeds","influence"}
        coverage(z,speed,parts)
        for k,v in parts.items():joined[k].extend(v)
    ar.put(dst/"proof"/"ledger.json",dict(inputs=proofs,tests=tests,statistics=paths))
    assert len(joined["confirmation"])==192
    assert sum(int(r["points"])for r in joined["confirmation"])==8*per
    table(dst/"confirmation.csv",joined["confirmation"])
    table(dst/"raw_diagnostics.csv",joined["diagnostics"])
    for k in ("influence","seeds","ranks","effects"):
        # Split by observation budget so individual CSVs remain easy to inspect.
        for track in TRACKS:
            table(dst/(track.lower()+"_"+k+".csv"),[q for q in joined[k]if q["track"]==track])
    for k,fields in (("diagnostics",()),("bins",("feature","bin")),("plans",("policy",)),
                     ("strata",("end","method"))):
        table(dst/(k+".csv"),average(joined[k],("track","gap","clock","panel",*fields)))
    return joined

def assess(joined):
    corr={(r["track"],int(r["gap"]),r["view"],r["panel"],r["clock"],r["reference"],r["cluster"]):r
        for r in joined["effects"]}
    nominated={(track,v):names(v,track)[0]for track in TRACKS for v in VIEWS}
    position={(r["track"],int(r["gap"]),r["view"],r["panel"],r["clock"]):int(r["rank"])
              for r in joined["ranks"] if r["method"]==nominated.get((r["track"],r["view"]))}
    summary={}
    brief=[]
    for track in TRACKS:
        outcome={}
        for g in GAPS:
            result={}
            for v in VIEWS:
                def lookup(p,t,ref,c):
                    pc=c if p in ("Cavity",*MACRO)else "Seed"
                    return corr[track,g,v,p,t,ref,pc]
                supported=[p for p in MAIN if all(float(lookup(p,t,"Envelope",c)["low_sim"])>0.
                                  for c in CLUSTERS for t in TICKS)]
                matched=("Matched","Learned","Fixed")if v=="decision"else ()
                refs=("Envelope","Single",*matched)
                macro=all(float(lookup("Primary",t,r,c)["low"])>0. and
                          float(lookup("Primary",t,r,c)["ratio_high"])<=1.01
                          for r in refs for c in CLUSTERS for t in TICKS)
                for t in TICKS:
                    q=lookup("Primary",t,"Envelope","Seed")
                    print("result",track,g,t,v,position[track,g,v,"Primary",t],
                          *[round(float(q[k]),7)for k in ("center","other","gain","low","high","ratio_high")],
                          supported,flush=True)
                result[v]=dict(macro=macro,simultaneous=supported,pass_all=macro and len(supported)==len(MAIN),
                       point_wins={t:[p for p in HISTORY if float(lookup(p,t,"Envelope","Seed")["gain"])>0.]
                                   for t in TICKS})
            criteria=(("paid","NoVectorStep"),("paid","RadialScore"),("paid","NoScoreLoss"),
                      ("decision","NoTypes"),("decision","BayesValue"))if track==PACK else (
                      ("paid","NoHistory"),("paid","Unscreened"),("paid","BrokenPairs"),
                      ("paid","NoShift"),("decision","FixedProxy"),("decision","BrokenPolicy"),
                      ("decision","RegimeValue"))
            attr={ref:all(float(corr[track,g,v,"Primary",t,ref,c]["low"])>0.
                         for c in CLUSTERS for t in TICKS)for v,ref in criteria}
            passed=all(q["pass_all"]for q in result.values())
            outcome[str(g)]=dict(views=result,comparisons=passed,mechanisms=attr,passed=passed and all(attr.values()))
        summary[track]=outcome
    for (track,g,v,p,t,ref,c),q in corr.items():
        if v in VIEWS and ref in BRIEF[v]:
            brief.append(dict(**q,rank=position[track,g,v,p,t]))
    return dict(primary={k:q["14"]["passed"]for k,q in summary.items()},
            supporting={k:q["4"]["passed"]for k,q in summary.items()},
            prng=PRNG,draws=DRAWS,tracks=summary),brief


def archive(home,dst):
    expected=("proof/split.json","proof/lock.json","proof/sealed.json","proof/ledger.json",
        "costs.csv","source.csv","policy.csv","speed.csv","latency.csv","support.csv","adaptation.csv",
        "raw_diagnostics.csv","diagnostics.csv","plans.csv","strata.csv","bins.csv",
        "confirmation.csv","outcome.json","brief.csv",*(t.lower()+"_"+kind+".csv"for t in TRACKS
        for kind in ("seeds","effects","ranks","influence")))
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
    out=home/("results68_"+h[:12]+".zip")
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
