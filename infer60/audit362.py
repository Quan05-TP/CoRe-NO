"""Audit published costs and recompute all primary predictions from raw stored outputs on CPU."""
from pathlib import Path
import csv,sys
import numpy as np
from .registry import ar,table
from .report69 import archive
from . import score360 as s
from . import boot361 as b
from .linear348 import STAMP,SPLIT
ROOT="audit362a"
LOCK="905031377bdc36ba9606ec690287553ceb0a8bed0d5744c624329fa0fc83582a"
def target(home):
    f=home/SPLIT/"split.json"
    assert ar.stamp(f)==STAMP
    a=ar.get(f)["inputs"]
    stack=[]
    for k in ("y0_test","y3_digit"):
        r=a[k]
        p=f.parent/(r["name"]+".npz")
        assert ar.stamp(p)==r["sha"]
        with np.load(p,allow_pickle=False)as f0:stack.append(f0["data"])
    return np.concatenate(stack).reshape(-1,16384).astype(np.float64)
def audit(root,home,i):
    y=target(home)
    d=np.sqrt((y*y).sum(1))
    lines=[]
    for case in (0,1):
        _,info=s.manifest(home,case)
        p=home/s.ROOT/f"err{case}_{i}.npz"
        assert ar.stamp(home/s.ROOT/"sealed.json")==b.LOCK
        assert ar.stamp(p)==ar.get(home/s.ROOT/"sealed.json")["errors"][f"{case}_{i}"]
        with np.load(p,allow_pickle=False)as f:e=f["e"]
        for j,axis in enumerate(s.AXES):
            for m,name in enumerate(s.MEDIUM):
                kind=s.PRIMARY[case]
                k=s.NAMES[case].index(kind)
                f,tag=info[(m,i,axis,kind)]
                assert ar.stamp(f)==tag
                with np.load(f,allow_pickle=False)as data:x=data["pred"].astype(np.float64)
                assert x.shape==y.shape and np.isfinite(x).all()
                err=np.sqrt(np.sum((x-y)**2,axis=1))
                dn=np.max(np.abs(d-e[m,j,k,:,3]))
                dv=np.max(np.abs(err-e[m,j,k,:,0]))
                for q,part in enumerate(s.SPLITS):
                    sl=b.SLICES[q]
                    z=err[sl]/d[sl]
                    lines.append(dict(mode=s.MODES[case],medium=name,axis=axis,part=part,slot=i,
                                 absolute=dv,denom=dn,mean=z.mean(),ratio=err[sl].sum()/d[sl].sum(),
                                 median=np.median(z),p90=np.percentile(z,90),max=z.max(),min=z.min(),
                                 worse_than_zero=int((z>1).sum()),n=len(z)))
                assert max(dn,dv)<2.e-10
    ar.put(root/f"check{i}.json",dict(rows=lines))
    print("end",i,flush=True)
def read(f):
    with f.open()as fp:return list(csv.DictReader(fp))
def times(home,case):
    f=(s.formal354,s.transfer358)[case]
    q=(s.known355,s.unknown359)[case]
    path=home/q.ROOT
    assert ar.stamp(path/"sealed.json")==[s.KNOWN,s.UNKNOWN][case]
    rec=ar.get(path/"sealed.json")
    assert ar.stamp(home/f.ROOT/"sealed.json")==rec["fit"]
    pred=read(path/"predictions.csv")
    rows=read(home/f.ROOT/"budget.csv")
    key=["kind","method"][case]
    SEED=f.SEEDS
    results=[]
    for a,axis in enumerate(s.AXES):
        for h in (range(3)if case else [-1]):
            matched=[r for r in rows if int(r.get("held",-1))==h and r["axis"]==axis]
            assert len(matched)==8*len(s.TRAIN[case])
            for z in SEED:
                group=[r for r in matched if int(r["seed"])==z]
                assert len({r["order"]for r in group})==1
                assert {r[key]for r in group}==set(s.TRAIN[case])
            for k in s.TRAIN[case]:
                z=[r for r in matched if r[key]==k]
                assert len(z)==8
                pred1=[p for p in pred if p["kind"]==k and p["axis"]==axis and (not case or int(p["m"])==h)]
                assert len(pred1)==(8 if case else 24)
                for p in pred1:
                    row=next(r for r in z if r["seed"]==p["seed"])
                    assert p["weights"]==row[("sha","weights")[case]]
                mean=lambda d,k:float(np.mean([float(r[k])for r in d]))
                vals=[float(r["seconds"])for r in z]
                ideal=[60,44][case]
                for r in z:
                    if a==0:assert int(r["updates"])==[4608,4096][case]
                    else:assert 0<=float(r["seconds"])-ideal<=float(r[("last_block","tail")[case]])+1.e-6
                    assert int(r["reviews"])==[6,4][case]
                results.append(dict(mode=s.MODES[case],axis=axis,method=k,held=h,parameters=int(z[0]["params"]),
                    updates=mean(z,"updates"),time=mean(z,"seconds"),setup=mean(z,"setup"),
                    validation=mean(z,("val_seconds","validate")[case]),min_time=min(vals),max_time=max(vals),
                    timing_over=max(vals)-ideal if a else 0.,selected=mean(z,"step"),
                    inference_ms=1000*mean(pred1,"seconds")/550,feature_ms=1000*mean(pred1,"bank")/550,
                    drift=max(float(v["drift"])for v in pred1),delta=max(float(v["delta"])for v in pred1)))
    return results
def summary(root,home):
    f=home/b.ROOT/"sealed.json"
    assert ar.stamp(f)==LOCK and ar.get(f)["score"]==b.LOCK
    checks=[r for i in range(8)for r in ar.get(root/f"check{i}.json")["rows"]]
    recorded=read(home/s.ROOT/"replicate.csv")
    for r in checks:
        both=[q for q in recorded if q["method"]==s.PRIMARY[s.MODES.index(r["mode"])] and
              all(q[k]==str(r[k])for k in ("mode","part","axis","medium","slot"))]
        assert len(both)==1
        assert all(abs(float(both[0][k])-r[k])<1.e-11 for k in ("mean","ratio"))
    accounts=times(home,0)+times(home,1)
    table(root/"cpu.csv",checks)
    table(root/"cost.csv",accounts)
    print("audit",len(checks),len(accounts),max(q["absolute"]for q in checks),max(q["denom"]for q in checks))
    for h in s.MODES:
        print(h,max(r["timing_over"]for r in accounts if r["mode"]==h))
    ar.put(root/"sealed.json",dict(boot=LOCK,audit=ar.stamp(root/"cpu.csv"),cost=ar.stamp(root/"cost.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["cpu.csv","cost.csv","sealed.json"],"pack362_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:audit(root,home,int(job))
