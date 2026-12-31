"""Aggregate old development contributions and verify controlled costs."""
from pathlib import Path
import sys,csv,numpy as np
from . import train130 as tr, data122 as d
from .wrap123 import load
from .registry import ar,table
from .report69 import archive


def read(path):
    with path.open()as h:return list(csv.DictReader(h))


def costs(home):
    pairs={}
    rows=[]
    for group in (111,113,117,118):
        base=home/f"selected{group}a"
        meta=ar.get(base/"weights.json")
        f=base/"fits.csv"
        assert meta["fits"]==ar.stamp(f)
        ds=read(f)
        assert len(ds)==864
        block={tuple(row[k]for k in ("slot","seed","train","valid","draw"))for row in ds}
        assert len(block)==8
        pairs[group]=block
        for row in read(base/"selected.csv"):
            k=row["arm"]
            clk=row["clock"]
            key=meta["choice"][k][clk]
            src=[v for v in ds if v["arm"]==k]
            direct=[v for v in src if v["rate"]==str(key["rate"])and v["tag"]==str(key["tag"])]
            assert len(direct)==8
            seconds=[float(v["seconds"])for v in direct]
            if clk=="time":assert max(seconds)<=162. and min(seconds)>0.
            if clk=="fixed":assert set(v["steps"]for v in direct)=={"24576"}
            all_fits=[v for v in src if v["tag"]=="time"]
            assert len(all_fits)==24
            n=sum(float(v["steps"])for v in direct)
            avg=lambda s:float(np.mean([float(v[s])for v in all_fits]))
            rows.append(dict(group=group,method=k,clock=clk,lr=row["lr"],
                    parameters=row["parameters"],seconds=np.mean(seconds),minimum=min(seconds),
                    maximum=max(seconds),updates=n/8.,examples=n*128./8.,
                    sweep_core_seconds=avg("total")*24,setup_average=avg("setup"),
                    validate_average=avg("evaluation"),source_setup_average=avg("prepare"),
                    selection=ar.stamp(base/"weights.json")))
    assert pairs[111]==pairs[113]and pairs[117]==pairs[118]
    for keys in ((0,1,4),):
        links=[{tuple(u[t]for t in keys)for u in gp}for gp in pairs.values()]
        assert all(v==links[0]for v in links)
    top=home/tr.SELECTION
    entries=read(top/"ledger.csv")
    assert len(entries)==432
    for i in range(8):
        active=[a for a in entries if a["slot"]==str(i)]
        assert len(active)==54
        fields=("parameters","truth","scale","prob","draw","lr","steps","samples","batch")
        assert len(set(tuple(a[k]for k in fields)for a in active))==1
    return rows


def wrap(home,root):
    files=[]
    def add(k,r):
        files.append(k+".csv")
        table(root/files[-1],r)
    rows=costs(home)
    add("source",rows)
    f=home/tr.SELECTION
    for k in ("weights.json","ledger.csv"):
        ar.write(root/k,(f/k).read_bytes())
        files.append(k)
    a=load(home/"test130a","dev")
    interventions=load(home/"test130a","control")
    detail=load(home/"test130a","stats")
    assert len(a)==20*24*3*8 and len(detail)==24*3*8
    assert len(interventions)==len(tr.m.OPTIONS)*len(detail)
    assert len({tuple(v[k]for k in ("method","slot","clock","panel","gap"))for v in a})==len(a)
    assert set(v["method"]for v in a)==set(tr.SHARED+tr.EXTRA)
    add("risk",a)
    add("changes",interventions)
    add("info",detail)
    arr=[]
    for method in tr.SHARED+tr.EXTRA:
        for clk in tr.CLOCKS:
            for g in tr.GAPS:
                trials=[v for v in a if v["method"]==method and v["clock"]==clk and int(v["gap"])==g]
                def value(p):
                    z=[float(v["error"])for v in trials if v["panel"]==p]
                    assert len(z)==8 and np.isfinite(z).all()
                    return np.mean(z)
                val={p:value(p)for p in d.ALL}
                mean=lambda t:np.mean([val[p]for p in t])
                z=dict(method=method,clock=clk,gap=g,challenge=mean(d.CHALLENGE),
                    insample=mean(d.TRAIN),**val)
                arr.append(z)
                if clk=="time":print(method,g,round(z["challenge"],6),flush=True)
    add("aggregate",arr)
    print("cost checks",len(rows),len(a),ar.stamp(f/"weights.json"))
    archive(home,root,files,"pack130_")


if __name__=="__main__":
    folder,path=sys.argv[1:]
    wrap(Path(path),Path(folder))
