"""Combine completed CUT decision diagnostics. No refitting or selection."""
from pathlib import Path
from statistics import mean
import sys,csv
from itertools import product
from .archive import get,put,stamp
from .span_score import rows
from .branch_responses import READERS,CLOCKS,GAPS,d,SEEDS

METHODS=("ridge","power","simple","kernels")
ORDERS=("direct","time","space")
SCOPES=("group","transfer")


def select(a,**kw):return [r for r in a if all(r[k]==str(v)for k,v in kw.items())]


def avg(q,k):return mean(float(r[k])for r in q)


def report(src,out):
    results=[]
    summary=[]
    files={}
    for k,t,p,s in product(READERS,CLOCKS,METHODS,SCOPES):
        path=src/"study"/f"{k}_{t}_{p}_{s}.csv"
        with path.open("r",encoding="utf-8",newline="")as f:
            records=list(csv.DictReader(f))
        files[path.name]=stamp(path)
        assert len(records)==36
        for r in records:
            assert (r["reader"],r["clock"],r["policy"],r["scope"])==(k,t,p,s)
            assert abs(sum(float(r[q])for q in ("tightMid","tightPast","wideMid","widePast"))-1.)<1.e-10
            assert abs(mean(float(r[f"s{j}"])for j in SEEDS)-float(r["spatial"]))<1.e-9
            assert float(r["oracle"])<=min(float(r[q])for q in ("spatial","best","balanced","uniform"))+1.e-10
            assert float(r["best"])<=float(r["balanced"])+1.e-10
        results.extend(records)
        for route in ORDERS:
            for g in (0,*GAPS):
                a=select(records,route=route)
                if g:a=select(a,gap=g)
                assert len(a)==(4 if g else 12)
                assert sorted(set(r["panel"] for r in a))==sorted(d.PANELS)
                def vs(q):return 100*(1-avg(a,"spatial")/avg(a,q))
                summary.append(dict(method=k,tick=t,fit=p,scope=s,route=route,gap=g,
                    spatial=avg(a,"spatial"),full=avg(a,"full"),gain_best=vs("best"),
                    gain_balanced=vs("balanced"),gain_uniform=vs("uniform"),
                    gain_full=100*(1-avg(a,"full")/avg(a,"fixed_full")),
                    ceiling=100*(1-avg(a,"oracle")/avg(a,"best")),
                    alignment=avg(a,"balanced")-avg(a,"spatial"),
                    composition=avg(a,"balanced")-avg(a,"best")))
    assert len(results)==1728 and len(summary)==576
    rows(out/"observations.csv",results)
    rows(out/"summary.csv",summary)
    ledgers={k:get(src/f"{k}.json") for k in d.PANELS}
    for k,v in ledgers.items():
        assert stamp(src/f"{k}.npz")==v["hash"] and v["dataset"]==d.REF
    put(out/"costs.json",dict(ledgers=ledgers,files=files,exploratory=True))


if __name__=="__main__":report(*map(Path,sys.argv[1:3]))
