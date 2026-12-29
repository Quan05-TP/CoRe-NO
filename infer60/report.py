"""Join signed H60 results, verify endpoints and export aggregate evidence."""
from pathlib import Path
import csv,io,sys,zipfile,itertools
from collections import defaultdict
import numpy as np
from reach53 import archive as ar
from .registry import (ORD,PRED,RED,ACQ,CTRL,SUMMARY,OBS,READERS,PRIMARY,MAIN,SLOTS,
                       NAMES,PANELS,SOLVER,NEURAL,LINEAR,TICKS,STEMS,table,gaps,sealed)
from .inference import readfile,labels
from .diagnostic import ALL,HISTORY,TAGS,WORLDS


def read(file,sha=None):
    if sha is not None:assert ar.stamp(file)==sha
    with file.open(newline="")as fp:
        yield from csv.DictReader(fp)


def aggregate(rows,by,exclude=("slot","seed")):
    data=defaultdict(list)
    for row in rows:data[tuple(row[k]for k in by)].append(row)
    for labels_,items in data.items():
        other={k:np.mean([float(r[k])for r in items])for k in items[0]
               if k not in by and k not in exclude}
        yield dict(**dict(zip(by,labels_)),**other,entries=len(items))


def diagnostic(home,final):
    src=home/"audit60a"
    for name,by in (("previous",("panel","gap","clock","method","policy")),
                    ("challenge",("tag","gap","clock","method","kind","view"))):
        items=[]
        for i in SLOTS:
            file=src/f"{name}{i}.csv"
            doc=ar.get(file.with_suffix(".json"))
            entries=list(read(file,doc["sha"]))
            assert len(entries)==doc["count"] and doc["slot"]==i
            items+=entries
        a=list(aggregate(items,by))
        assert all(row["entries"]==8 for row in a)
        if name=="challenge":
            for row in a:
                if row["kind"]=="silent":
                    assert row["risk"]>=1.-1.e-6 and row["sensitivity"]<2.e-5
        table(final/(name+".csv"),a)
    arr=[r for i in range(3) for r in read(home/"breakdown60a"/f"old{i}.csv")]
    table(final/"early_attribution.csv",aggregate(arr,("panel","tick","stage")))
    rows=[r for i in SLOTS for r in read(home/"phase60a"/f"trial{i}.csv")]
    table(final/"exploratory_phase.csv",aggregate(rows,("benchmark","gap","action","method")))
    rows=[r for i in range(3)for r in read(home/"early60a"/f"early{i}.csv")]
    table(final/"early.csv",aggregate(rows,("panel","reader","group","measure")))


def statistics(home,final,seal):
    src=home/"stats60a"
    outputs=defaultdict(list)
    tables=set()
    for slot in SLOTS:
        path=src/str(slot)
        info=ar.get(path/"done.json")
        assert info["seal"]==seal and info["slot"]==slot
        for filename,sha in info["files"].items():
            group=filename.split("_")[-1].split(".")[0]
            assert group in ("ranks","effects","seeds")
            assert filename not in tables
            tables.add(filename)
            outputs[group].extend(read(path/filename,sha))
    assert len(tables)==2*3*(5+4+14+1)
    for kind,rows in outputs.items():
        assert rows
        table(final/(kind+".csv"),rows)
    return outputs


def assess(data):
    lookup={(r["tick"],r["panel"],r["view"],r["reference"]):r
           for r in data["effects"]if r["gap"]=="14"}
    confirmed=[]
    info={}
    for p in STEMS:
        if all(float(lookup[t,p,"paid","Envelope"]["low_sim"])>0 for t in TICKS):
            confirmed.append(p)
    for t in TICKS:
        def passed(v,c):
            a=lookup[t,"Macro",v,c]
            return float(a["low"])>0 and float(a["ratio_high"])<=1.01
        scores={}
        for view,controls in (("paid",("Single","Envelope","Established","Previous","Trace","AKR",
                                      "Zero","Gradient","NoReject")),
                              ("decision",("Matched","Fixed","Learned","Variance","Envelope")),
                              ("joint",("Single","Envelope","OtherReaders")),
                              ("Even",("Single","Envelope"))):
            scores[view]={}
            for c in controls:
                a=lookup[t,"Macro",view,c]
                scores[view][c]=dict(passed=passed(view,c),wins=int(a["wins"]),
                          **{k:float(a[k])for k in ("center","other","gain","low","high","ratio_high")})
        scores["reader_gate"]=all(passed("paid",c)for c in ("Single","Envelope"))
        scores["policy_gate"]=all(passed("decision",c)for c in ("Matched","Fixed","Learned","Variance"))
        scores["points_first"]=[p for p in STEMS if float(lookup[t,p,"paid","Envelope"]["gain"])>0.]
        info[t]=scores
    reader=all(info[t]["reader_gate"]for t in TICKS)and len(confirmed)>=2
    policy=all(info[t]["policy_gate"]for t in TICKS)
    return dict(reader=reader,decision=policy,combined=reader and policy,individual=confirmed,
                checks=info,stress_in_primary=False)

def extras(home,final,key):
    # Retain pitch and time strata separately. Do not promote to new tests.
    rows=[]
    freq=[]
    calibration=[]
    hist=[]
    for tick in TICKS:
        for slot in SLOTS:
            root=home/RED/tick/str(slot)
            m=ar.get(root/"unit.json")
            assert m["seal"]==key
            calibration.extend(read(root/"calibration.csv",m["calibration"]))
            hist.extend(read(root/"bins.csv",m["bins"]))
            for p in PANELS:
                d=readfile(home,tick,slot,p,key)
                z=d["reader"]
                for i,g in enumerate(gaps(p)):
                    meta=dict(tick=tick,slot=slot,panel=p,gap=g)
                    obs=d["frequency"][i].mean(0)
                    assert np.isclose(obs.sum(),1.)
                    freq.append(dict(**meta,**dict(zip(NAMES,obs))))
                    # Recheck aggregate loss independently with one row per trajectory.
                    assert np.allclose(z[i,:,0,0],d["policy"][i,:,0])
                    if p=="Maxwell" or g==14:
                        for split in ("pitch","era"):
                            for value in sorted(set(d[split].tolist())):
                                mask=d[split]==value
                                denom=d["target"][mask].sum(0)
                                assert (denom>0).all()
                                score=z[i,mask,0].sum(0)/denom
                                for name,v in zip(READERS,score):
                                    rows.append(dict(**meta,stratum=split,value=value,
                                        method=name,center=v[0],full=v[1]))
    table(final/"strata.csv",aggregate(rows,("tick","panel","gap","stratum","value","method")))
    table(final/"frequency.csv",aggregate(freq,("tick","panel","gap")))
    table(final/"calibration.csv",aggregate(calibration,("panel","tick","gap")))
    table(final/"reliability.csv",hist)


def package(final):
    # Explicit allowlist only. Never publish fields, weights, raw logs or secrets.
    allowed={"proof/input.json","proof/audit.json","proof/locked.json","proof/sealed.json",
           "budget.csv","latency.csv","outcome.json","frequency.csv","strata.csv",
           "previous.csv","challenge.csv","early_attribution.csv","early.csv","exploratory_phase.csv",
           "calibration.csv","reliability.csv","ranks.csv","effects.csv","seeds.csv",
           "proof/banks.json","proof/recovery.json","proof/controlled.json"}
    keys={}
    for s in sorted(allowed):
        f=final/s
        assert f.is_file() and f.stat().st_size<25_000_000,s
        keys[s]=ar.stamp(f)
    manifest=final/"manifest.json"
    ar.put(manifest,dict(sha256=keys))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED,compresslevel=7)as z:
        for f in sorted(allowed|{"manifest.json"}):
            z.writestr(zipfile.ZipInfo(f),(final/f).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    sha=ar.sha(buf.getvalue())
    p=final.parent/("results60_"+sha[:12]+".zip")
    ar.write(p,buf.getvalue())
    print("archive",p.name,len(buf.getvalue()),sha,flush=True)


def proof(home,final,key):
    rec,lock=sealed(home,key)
    root=final/"proof"
    for path,other,h in ((home/OBS/"manifest.json",root/"input.json",rec["split"]),
        (home/ORD/"locked.json",root/"locked.json",rec["lock"]),
        (home/PRED/"sealed.json",root/"sealed.json",key),
        (home/ORD/"budget.csv",final/"budget.csv",lock["budget"]),
        (home/PRED/"latency.csv",final/"latency.csv",rec["latency"])):
        assert ar.stamp(path)==h
        ar.write(other,path.read_bytes())
    ar.write(root/"audit.json",(home/OBS/"audit.json").read_bytes())
    banks={}
    for tick in TICKS:
        for slot in SLOTS:
            m=ar.get(home/ACQ/tick/str(slot)/"source.json")
            assert m["reader"]==lock["weights"][str(slot)][PRIMARY] and m["clock"]==tick
            banks[f"{tick}{slot}"]=m
    assert len({v["source"]for v in banks.values()})==1
    ar.put(root/"banks.json",banks)
    files={}
    for panel in PANELS:
        info=ar.get(home/OBS/(panel+".json"))
        files[panel]=[dict(index=d["unit"],digest=d["stamp"],
                        rows=len(d["proof"]["initial"]),start=d["proof"]["initial"],
                        sequence=d["proof"]["block"])for d in info]
    ar.put(root/"recovery.json",files)
    groups={}
    for tag in TAGS:
        for g in (4,8,14):
            digests=[]
            diff=[]
            for slot in SLOTS:
                f=home/"proof60a"/f"{tag}_{g}_{slot}.npz"
                h=ar.get(f.with_suffix(".json"))["sha"]
                q=ar.load(f,h)
                diff.append(float(q["discrepancy"].max()))
                assert np.array_equal(q["x"][:,1,0],q["x"][:,1,1])
                digests.append(h)
            groups[f"{tag}{g}"]=dict(largest_adjustment=max(diff),hashes=digests)
    ar.put(root/"controlled.json",groups)


def brief(data,result):
    print("decision",result["reader"],result["decision"],result["individual"])
    for q in data["effects"]:
        if q["gap"]!="14":continue
        if (q["view"]=="paid" and (q["reference"]=="Envelope"or
               q["panel"]=="Macro" and q["reference"]in("Single","Trace","AKR","Zero","Gradient","Established")))or(
               q["view"]=="decision"and q["panel"]=="Macro"and q["reference"]in("Fixed","Matched","Learned","Variance")):
            print(q["tick"],q["view"],q["panel"],q["reference"],q["best"][:36],
                  *[round(float(q[k]),6)for k in ("center","other","gain","low","high","ratio_high")])


def run(home,key):
    final=home/SUMMARY
    proof(home,final,key)
    data=statistics(home,final,key)
    result=assess(data)
    brief(data,result)
    ar.put(final/"outcome.json",result)
    extras(home,final,key)
    diagnostic(home,final)
    package(final)


if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2])
