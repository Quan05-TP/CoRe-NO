"""Join fixed, timed and depth results on previously released development data."""
import csv,json
import numpy as np
from threadpoolctl import threadpool_limits
from resolve31 import propagation as P
from aperture32 import gaussian as G
from . import source,guard,study


def compile_models(args,folder,dest,models,seed=study.SEEDS[0],expanded=False):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    phase=[]
    clocks=[]
    historical=list(source.released(args[2]))
    passed=set()
    with threadpool_limits(1):
        for k in models:
            stem=folder/(k+"_"+str(seed))
            meta=json.loads(stem.with_suffix(".json").read_bytes())
            assert meta["model"]==k and meta["seed"]==seed
            passed.add(meta["draw"])
            with stem.with_suffix(".csv").open()as f:
                tab=list(csv.DictReader(f))
            count=51 if expanded else 39
            assert len(tab)==2*count
            rows.extend(tab)
            with np.load(stem.with_suffix(".npz"))as responses:
                for clock,(n,dur)in meta["used"].items():
                    assert n%meta["quantum"]==0
                    assert clock!="time" or dur<=meta["limit"]
                    records=[r for r in tab if r["budget"]==clock]
                    assert len(records)==count and len(set(r["panel"]for r in records))==count
                    info=dict(model=k,seed=seed,budget=clock)
                    cost={j:meta[j] for j in ("init","setup","gpu","peak","batch","lr","limit","parameters","draw")}
                    clocks.append(dict(**info,**cost,seconds=dur,steps=n,
                                       inference=float(records[0]["inference"])))
                    for key,(x,y),g in historical:
                        v=responses[clock+key]
                        assert v.shape==y.shape
                        row=[r for r in records if r["panel"]==key][0]
                        assert row["split"]=="Historical" and int(row["steps"])==n
                        t=source.D.I.CORE
                        skill=G.stats(y[:,t],v[:,t])["skill"]
                        np.testing.assert_allclose(skill,float(row["skill"]),atol=.00008)
                        values=P.measured(P.feature(y),v).mean(0)
                        for s,m in enumerate(values):
                            phase.append(dict(**info,panel=key,depth=s+1,**P.report(m)))
    assert len(passed)==1
    for name,data in [("scores",rows),("phase",phase),("clocks",clocks)]:
        G.save(dest/(name+".csv"),data)
    return len(rows),len(phase),len(clocks),passed.pop()


def summarize(dest):
    with (dest/"scores.csv").open()as f:
        tab=list(csv.DictReader(f))
    for clock in ("fixed","time"):
        m={k:{} for k in sorted(set(r["model"]for r in tab))}
        for r in tab:
            if r["budget"]==clock:m[r["model"]][r["panel"]]=float(r["skill"])
        print(clock)
        names=list(next(iter(m.values())))
        for name in names[:7]+["Room","CrossH","CrossV"]:
            val={k:np.mean([v for n,v in r.items()if n.startswith(name)])for k,r in m.items()}
            print(name," ".join(f"{k} {val[k]:.2f}"for k in sorted(val,key=val.get,reverse=True)[:4]))
