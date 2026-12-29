"""Verify and combine the locked transfer study on the research volume."""
import io,sys,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from .report import read,aggregate
from .registry import ar,SLOTS,TICKS,table,thefile
from .prospect import SPLIT,REGISTER,CHOICE,PREDS,MODEL,STRATEGY
from .companion import sealed
from .outcome import OUT
from .inference61 import SETTINGS,EQUATIONS,VIEWS,groups,names,nominees,PRNG

STATS="stats61a"
REPORT="report61a"


def ratings(home,final,seal):
    joined=defaultdict(list)
    for slot in SLOTS:
        root=home/STATS/str(slot)
        d=ar.get(root/"proof.json")
        assert d["seal"]==seal and d["clock"]==TICKS[slot//4]
        for file,h in d["files"].items():
            tag,kind=file[:-4].rsplit("_",1)
            assert tag in VIEWS and kind in ("rank","effect","seeds")
            for row in read(root/file,h):
                assert row["view"]==tag and row["clock"]==d["clock"]
                assert np.isfinite(float(row["gain" if kind!="rank" else "center"]))
                joined[kind].append(row)
    panels=(*EQUATIONS,"New","Four")
    for column,fields in (("effect",("reference",)),("rank",("method",)),("seeds",("reference","seed"))):
        rows=joined[column]
        axis=("view","panel","clock")+fields
        keys={tuple(row[k]for k in axis)for row in rows}
        assert len(rows)==len(keys)
        if column!="seeds":
            assert keys=={(v,p,t,n)for v in VIEWS for p in panels for t in TICKS
                     for n in (names(v) if column=="rank" else (*groups(v),"Single"))}
        table(final/(column+"s.csv" if column!="seeds" else "seeds.csv"),rows)
    return joined


def assess(joined):
    grid={(r["view"],r["panel"],r["clock"],r["reference"]):r for r in joined["effect"]}
    rank={(r["view"],r["panel"],r["clock"],r["method"]):r["rank"]for r in joined["rank"]}
    decision={}
    for label,fields in SETTINGS:
        views={}
        for view in VIEWS:
            controls=groups(view)
            pos=[k for k in fields if all(float(grid[view,k,t,"Envelope"]["low_sim"])>0 for t in TICKS)]
            doc={}
            for tick in TICKS:
                results={}
                for k in ("Envelope","Single","Established","Previous","Gradient","AKR","Trace","Resolve",
                          "Zero","NoAnchor","NoCheck","Fixed","Learned","Analytic","Uniform","Matched","Back"):
                    if k not in controls and k!="Single":continue
                    z=grid[view,label,tick,k]
                    results[k]=dict(best=z["best"],wins=int(z["wins"]),
                        passed=float(z["low"])>0 and float(z["ratio_high"])<=1.01,
                        **{n:float(z[n])for n in ("center","other","gain","low","high","ratio_high")})
                r=results["Envelope"]
                place=int(rank[view,label,tick,nominees(view)])
                doc[tick]=dict(comparisons=results,rank=place,
                   panels_won=[p for p in fields if float(grid[view,p,tick,"Envelope"]["gain"])>0])
                if label=="New":
                    print(tick,view,place,*[round(r[k],6)for k in ("center","other","gain","low","high","ratio_high")])
            across=all(doc[t]["comparisons"][k]["passed"]for t in TICKS for k in ("Envelope","Single"))
            views[view]=dict(both=across,confirmed=pos,passes=across and len(pos)>=2,checks=doc)
        primary=all(views[k]["passes"]for k in ("paid","decision","joint"))
        decision[label]=dict(views=views,primary=primary,
                         secondary=views["replication"]["passes"] and views["lead_grid"]["passes"])
    return dict(decisions=decision,primary=all(v["primary"]for v in decision.values()),
           secondary_new=decision["New"]["secondary"],draws=10000,prng=PRNG,novel=list(EQUATIONS[1:]))


def supplemental(home,final,seal):
    items=defaultdict(list)
    evidence={}
    for slot in SLOTS:
        root=home/OUT/str(slot)
        meta=ar.get(root/"manifest.json")
        assert meta["seal"]==seal
        for key,h in meta["files"].items():assert ar.stamp(thefile(root,key))==h
        for name,h in meta["extras"].items():
            items[name].extend(read(root/(name+".csv"),h))
        evidence[str(slot)]={"score":meta,"statistics":ar.get(home/STATS/str(slot)/"proof.json")}
        for base,stem in (("guard61a","guard"),("ambiguity61a","cases")):
            f=home/base/f"{stem}{slot}.csv"
            h=ar.stamp(f)
            evidence[str(slot)][stem]=h
            items[stem].extend(read(f,h))
    ar.put(final/"proof"/"ledger.json",evidence)
    for k,axes in (("actions",("tick","panel","action")),("strata",("tick","panel","group","level")),
             ("guard",("group","noise","action","method")),("cases",("law","kind","clock"))):
        combined=list(aggregate(items[k],axes))
        assert all(q["entries"]==8 for q in combined)
        table(final/(k+".csv"),combined)
    # Conditional coverage is pooled by the number of actual changes.
    by=defaultdict(list)
    table(final/"details.csv",items["diagnostics"])
    for row in items["diagnostics"]:
        by[row["tick"],row["panel"]].append(row)
    data=[]
    for seq in by.values():
        assert len(seq)==8
        rate=sum(float(r["changed"])for r in seq)
        ok=sum(float(r["changed"])*float(r["cover_changed"] or 0.)for r in seq)
        row,=aggregate(seq,("tick","panel"),exclude=("slot","cover_changed"))
        row["cover_changed"]=ok/rate if rate else ""
        data.append(row)
    assert len(data)==8
    table(final/"diagnostics.csv",data)


def publish(home,key):
    rec,choice=sealed(home,key)
    final=home/REPORT
    for name,f,h in (("proof/split.json",home/SPLIT/"manifest.json",REGISTER),
        ("proof/lock.json",home/CHOICE/"lock.json",rec["lock"]),
        ("proof/sealed.json",home/PREDS/"sealed.json",key),
        ("latency.csv",home/PREDS/"time.csv",rec["clock"])):
        assert ar.stamp(f)==h
        ar.write(final/name,f.read_bytes())
    joined=ratings(home,final,key)
    decision=assess(joined)
    print("primary",decision["primary"],"secondary",decision["secondary_new"])
    ar.put(final/"outcome.json",decision)
    supplemental(home,final,key)
    allowed={"proof/split.json","proof/lock.json","proof/sealed.json","proof/ledger.json",
        "latency.csv","outcome.json","diagnostics.csv","details.csv","actions.csv","strata.csv",
        "guard.csv","cases.csv","effects.csv","seeds.csv","ranks.csv"}
    keys={}
    for k in sorted(allowed):
        f=final/k
        assert 0<f.stat().st_size<25_000_000
        keys[k]=ar.stamp(f)
    ar.put(final/"manifest.json",dict(sha256=keys))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for k in sorted(allowed|{"manifest.json"}):
            z.writestr(zipfile.ZipInfo(k),(final/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    out=home/("results61_"+h[:12]+".zip")
    ar.write(out,buf.getvalue())
    print("archive",out.name,len(buf.getvalue()),h,flush=True)


if __name__=="__main__":publish(Path(sys.argv[1]),sys.argv[2])
