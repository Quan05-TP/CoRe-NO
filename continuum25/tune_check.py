"""Check actual study clocks and training inputs on every tuning run."""
import sys,numpy as np,zipfile,json
from pathlib import Path
from . import measure as A, tune as U, meter as M
from .isolation_check import diagnostic
OLD="a98c4a6152100458a9b0d8e0fede5e0e3e1416104dc65115405816da2dfbfd9f"
PIN="df5cbc4f50cb2955694d23729b47727b6d45de2f254e2017514894355be9e00a"


def clock(t,limit=None):
    v=t["history"]
    step=t["quantum"]
    assert [r[0]for r in v]==list(range(step,step*(1+len(v)),step))
    assert np.min(np.diff([0.]+[r[1]for r in v]))>0.
    # JSON converts the timed (step, elapsed) tuple to a two-item list.
    # Compare the same exact values and keys after wire normalization.
    selected=M.choose_cap(v,t["fixed"],t["limit"])
    assert t["used"]=={k:list(pair)for k,pair in selected.items()}
    if limit is not None:
        assert t["limit"]==limit
    assert t["lr"]==M.LR and t["batch"]==M.BATCH
    assert np.isfinite([*np.asarray(v).ravel(),t["final_loss"]]).all()
    assert len(t["draw"])==64


def verify(path,out,sha):
    assert M.sha(path)==sha
    names={f"tune/{U.MODES[j%2]}_{s}_{a}.json":(j,s,a,n)
           for j in range(8)for a,s,n in U.jobs(j)}
    assert len(names)==160
    cache={}
    draws={}
    meta=[]
    records=[]
    short=[]
    probe=[]
    legacy=[]
    with zipfile.ZipFile(path)as archive:
        assert len(set(archive.namelist()))==len(archive.namelist())
        assert archive.testzip()is None
        assert set(k for k in archive.namelist()if k.startswith("tune/"))==set(names)
        for name,(j,s,a,n)in sorted(names.items()):
            raw=archive.read(name)
            d=json.loads(raw)
            u=d["mode"]
            assert d["slot"]==j and u==U.MODES[j%2]and s==d["seed"]and a==d["arm"]
            assert PIN==d["code"]and "A800"in d["device"]and len(d["weights"])==64
            c=d["clock"]
            assert len(d["history"])==1
            h=d["history"][0]
            clock(c,15. if n==2048 else 18.)
            assert c["seed"]==s and c["parameters"]==d["parameters"]
            assert c["fixed"]==h["steps"]==n and h["elapsed"]==c["used"]["fixed"][1]
            key=(n,s)
            assert draws.setdefault(key,c["draw"])==c["draw"]
            k=A.ident(json.dumps(d["meta"],sort_keys=True).encode())
            assert cache.setdefault(u,k)==k
            item=dict(arm=a,mode=u,seed=s,parameters=d["parameters"],step=n)
            meta.append(dict(**item,sha=A.ident(raw),model=d["weights"],data=k,
                             draw=c["draw"],slot=j,version=d["version"]))
            assert "original"not in d or d["original"]==OLD
            assert set(d["fp32"])==set(h["score"])==set(A.KEYS)
            a0=np.array([[d["fp32"][k],h["score"][k]] for k in A.KEYS])
            assert np.isfinite(a0).all()
            probe.append(dict(**item,**diagnostic(d["checks"]),reused=int("original"in d),
                             delta=float(np.abs(a0[:,0]-a0[:,1]).max())))
            legacy.append(dict(**item,**h["score"]))
            row=dict(**item,elapsed=h["elapsed"],setup=c["setup"],
                     us_per_step=1.e6*(h["elapsed"]-c["history"][0][1])/(n-c["quantum"]))
            if n==2048:
                short.append(row)
            else:
                assert set(h["score"])==set(A.KEYS)
                assert np.isfinite(list(h["score"].values())).all()
                records.append(dict(**row,**d["fp32"],telemetry=h["util"]))
    assert len(records)==128 and len(short)==32
    out.mkdir(exist_ok=True,parents=True)
    avg=[]
    for arm in U.ARMS:
        for mode in ("AllLayouts",*U.MODES):
            v=[r for r in records if r["arm"]==arm and
               (mode=="AllLayouts"or r["mode"]==mode)]
            assert len(v)==(4 if mode=="AllLayouts"else 2)
            avg.append(dict(arm=arm,mode=mode,n=len(v),
                            **{k:float(np.mean([r[k]for r in v]))for k in ("elapsed",*A.KEYS)}))
    for file,rows in (("means",avg),("curves",records),("identity",meta),("timing",short),("audit",probe),("legacy",legacy)):
        A.table(out/(file+".csv"),rows)
    (out/"archive.sha256").write_text(sha+"  "+path.name+"\n",encoding="utf8")
    print("steps",list(draws),"trials",len(records),len(short))


if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
