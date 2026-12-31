"""Tables, verdict and complete prediction ledger, with no per-view export."""
from pathlib import Path
import csv,sys,numpy as np
from . import estimate133 as e,reduce133 as r
from .registry import ar,table
from .report69 import archive

div=r.legacy.div
P=e.P
GAPS=(14,4)
SCORE=("panel","gap","clock","loss")


def read(path):
    with path.open()as f:return list(csv.DictReader(f))


def ledger(home,doc):
    folder=home/r.lock.spec.ROOT
    rows=[]
    for tag,record in doc["records"].items():
        for label,checks in record["files"].items():
            file=folder/label
            meta=file.with_suffix(".json")
            assert ar.stamp(meta)==checks["metadata"]
            text=ar.get(meta)
            assert text["digest"]==checks["digest"]==ar.stamp(file)
            rows.append(dict(panel=tag,stage=file.parent.name,path=label,**checks,
                    n=record["n"],t=record["t"],size=file.stat().st_size,
                    slot=text.get("slot",""),clock=text.get("clock",""),peak=text.get("peak",""),
                    seconds=text.get("seconds",""),setup=text.get("setup","")))
    assert len(rows)==len({v["path"]for v in rows})==r.lock.FILES
    return rows


def intervals(home,key):
    root=home/e.ACCOUNT
    data=[]
    for i,config in enumerate(e.CONFIGS):
        f=root/f"interval{i}.csv"
        note=ar.get(f.with_suffix(".json"))
        assert note["seal"]==key and note["sha"]==ar.stamp(f)
        assert tuple(note["config"])==config
        for row in read(f):
            assert (row["grouping"],int(row["gap"]),row["clock"],row["loss"])==config
            assert int(row["missing"])+int(row["valid"])==e.DRAWS
            data.append(row)
    return data


def record(z):
    return dict(error=z.mean(),sd=z.std(ddof=1),min_slot=z.min(),max_slot=z.max())


def scores(values,labels,g):
    # Ratios are formed separately inside each study before averaging.
    pools=r.pools(labels)
    target=labels.index(e.MAIN)
    allrows=[]
    summary=[]
    points={}
    for j,clock in enumerate(r.CLOCKS):
        for h,loss in enumerate(r.LOSS):
            scores=[div(v["num"][:,:,j,h].sum(0),v["den"][:,h].sum())for v in values]
            average=np.mean(scores,axis=0)
            for name,z in zip((*P,"Five"),(*scores,average)):
                base=dict(panel=name,gap=g,clock=clock,loss=loss)
                y=z.mean(0)
                assert z.shape==(r.K,len(labels))
                if np.isfinite(y).all():np.testing.assert_allclose(y[labels.index("Zero")],1.)
                for k,label in enumerate(labels):
                    allrows.append(dict(**base,method=label,**record(z[:,k])))
                for pool,ids in pools.items():
                    best=y[ids].min()
                    top=ids[np.argmin(y[ids])]
                    ok=np.isfinite(best) and np.isfinite(y[target])
                    group_best=np.mean([w.mean(0)[ids].min()for w in scores])if name=="Five"else best
                    per_seed=z[:,ids].min(1)-z[:,target]
                    summary.append(dict(**base,pool=pool,n=len(ids),primary=y[target],
                            top=labels[top]if ok else "",best=best,margin=best-y[target],
                            systems=group_best,systems_margin=group_best-y[target],
                            lower=int(np.sum(y[ids]<y[target]))if ok else "",
                            ties=int(np.sum(y[ids]==y[target]))if ok else "",
                            seed_best_wins=int(np.sum(per_seed>0))if ok else ""))
                for q,val in e.summarize(y[None],labels,pools).items():
                    points[(g,clock,loss,name,q)]=val[0]
                if name=="Five":
                    for row in summary[-len(pools):]:
                        for q in ("systems","systems_margin"):
                            points[(g,clock,loss,name,row["pool"]+"_"+q)]=row[q]
    return allrows,summary,points


def details(values,g):
    conditional=[]
    population=[]
    timecourse=[]
    for name,v in zip(P,values):
        ticks=v["ticks"]
        n,t=ticks.shape
        assert np.all(ticks==ticks[0]) and v["time"].shape==(n,t,r.K,len(r.WATCH))
        assert v["audit"].max()<=1.
        common=dict(panel=name,gap=g)
        power=v["qnorm"]
        np.testing.assert_allclose(power.sum(1),v["den"][:,0])
        sizes={k:len(np.unique(v[k]))for k in r.GROUPS}
        population.append(dict(**common,views=n,requests=n*t,**sizes,
                 zero=int(np.sum(power==0.)),diagnostic_tolerance_ratio=v["audit"].max(),
                 **{k+"_sum":v["den"][:,j].sum()for j,k in enumerate(r.LOSS)}))
        for j,tick in enumerate(ticks[0]):
            den=power[:,j].sum()
            result=div(v["time"][:,j].sum(0),den)
            for l,name2 in enumerate(r.WATCH):
                timecourse.append(dict(**common,tick=tick,den=den,method=name2,**record(result[:,l])))
        for j,clock in enumerate(r.CLOCKS):
            total=v["details"][:,:,j].sum((0,1))
            assert np.isclose(total[:,r.DETAIL.index("points")].sum(),n*t*r.K)
            for b,row in enumerate([*total,total.sum(0)]):
                z=dict(zip(r.DETAIL,row))
                ratio=lambda x,y:float(div(z[x],z[y]))
                conditional.append(dict(**common,clock=clock,bin=b if b<len(total)else "all",
                    points=int(z["points"]),weight=z["weight"],energy=z["signal_sq"],
                    lower=ratio("mean_lower","points"),a=ratio("a","points"),b=ratio("b","points"),
                    drift=ratio("shift","points"),size=ratio("actual_size","points"),
                    gain=ratio("measured","signal_sq"),claim=ratio("claimed","signal_sq"),
                    reduction=ratio("reduction","weight"),moving=ratio("moved","weight"),
                    fail_when_moving=ratio("fail","moved"),worse_when_moving=ratio("worse","moved")))
    return population,timecourse,conditional


def run(root,home,key):
    doc=r.verified(home,key)
    labels=doc["readers"]
    data=intervals(home,key)
    verdict=e.classify(data)
    from . import audit133
    results={"intervals":data,"ledger":ledger(home,doc),"audit":audit133.collect(home,key)}
    check={}
    for g in GAPS:
        group=e.data(home,key,g)
        rows,refs,points=scores(group,labels,g)
        check.update(points)
        pop,bytime,cov=details(group,g)
        assert sum(row["requests"]for row in pop)==6420
        assert sum(row["views"]for row in pop)==690 and sum(row["run"]for row in pop)==370
        for name,x in zip(("scores","ranking","population","timecourse","diagnostic"),
                            (rows,refs,pop,bytime,cov)):
            results.setdefault(name,[]).extend(x)
        for row in refs:
            if row["clock"]=="time"and row["loss"]=="center"and (
                    row["pool"]=="main"or row["panel"]=="Five"):
                print(g,row["panel"],row["pool"],row["top"],
                      *[round(row[k],6)for k in ("primary","best","systems_margin")],flush=True)
    assert len(results["scores"])==len(labels)*2*3*3*6
    for row in data:
        if row["panel"].startswith("Omit"):continue
        loc=(int(row["gap"]),row["clock"],row["loss"],row["panel"],row["quantity"])
        np.testing.assert_allclose(check[loc],float(row["point"]),rtol=1.e-9,atol=1.e-11,equal_nan=True)
    proof=dict(primary=e.MAIN,seal=key,verdict=verdict,draws=e.DRAWS,
               selection=doc["keys"],calibration=doc["adapt"],revision=r.REV,level=e.ALPHA,
               bins=r.BINS,clock=r.CLOCKS,panels=P,groups=r.GROUPS,decisions=doc["decisions"],
               estimators={k:[labels[j]for j in v]for k,v in r.pools(labels).items()})
    ar.put(root/"proof.json",proof)
    names=["proof.json"]
    for name,rows in results.items():
        names.append(name+".csv")
        table(root/names[-1],rows)
    print(verdict,flush=True)
    archive(home,root,names,"pack133_")


if __name__=="__main__":
    dest,path,key=sys.argv[1:]
    run(Path(dest),Path(path),key)
