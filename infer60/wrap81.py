"""Collate the matched H81, H83, H91, H111, H113, H117 and H118 fits, controls and held-out diagnostics."""
from pathlib import Path
import sys,csv
import numpy as np
from . import choose81 as s1,choose83 as s3,choose91 as s9,choose111 as s11,choose113 as s13,choose117 as s17,choose118 as s18
from .registry import ar,table,SLOTS
from .report69 import archive


def merge(files):
    return [row for f in files for row in csv.DictReader(open(f))]


def collect(home,root,key,version):
    assert version in ("81","83","91","111","113","117","118")
    choose={"81":s1,"83":s3,"91":s9,"111":s11,"113":s13,"117":s17,"118":s18}[version]
    prefix=home/choose.SELECTION
    model=ar.get(prefix/"weights.json")
    assert ar.stamp(prefix/"weights.json")==key
    assert ar.stamp(prefix/"fits.csv")==model["fits"]
    assert ar.stamp(prefix/"source.csv")==model["source"]
    assert len(merge([prefix/"fits.csv"]))==len(choose.tr.ARMS)*3*6*8
    valid=home/f"valid{version}a"
    scores=merge([valid/f"score{i}.csv" for i in SLOTS])
    n=16 if version=="81"else 6 if version in ("113","118")else 12
    assert len(scores)==8*n*3*12*2
    assert len({(r["gap"],r["slot"],r["clock"],r["arm"],r["panel"])for r in scores})==len(scores)
    assert len(list(valid.glob("*.json")))==8*3*12*2
    for f in sorted(valid.glob("*.json")):
        d=ar.get(f)
        assert d["key"]==key and len(d["labels"])==n
        assert ar.stamp(f.with_suffix(".npz"))==d["sha"]
    pooled=[]
    for g in (14,4):
        for arm in sorted({r["arm"]for r in scores}):
            for clock in choose.CLOCKS:
                trial=[r for r in scores if int(r["gap"])==g and r["arm"]==arm and r["clock"]==clock]
                assert len(trial)==96
                res=dict(gap=g,reader=arm,clock=clock)
                for k in (("error","full") if version=="81"else ("error",)):
                    arr=np.array([float(r[k])for r in trial]).reshape(8,12)
                    assert np.isfinite(arr).all()
                    res[k]=arr.mean()
                    res[k+"_seed_sd"]=arr.mean(1).std(ddof=1)
                pooled.append(res)
        for clock in choose.CLOCKS:
            t=[v for v in pooled if v["gap"]==g and v["clock"]==clock]
            print(g,clock," ".join("%s %.5f"%(r["reader"],r["error"]) for r in sorted(t,key=lambda r:r["error"])[:5]))
    names=[]
    def add(k,z):
        table(root/(k+".csv"),z)
        names.append(k+".csv")
    add("neural",scores)
    add("macro",pooled)
    refs={k:prefix/f for k,f in (("fits","fits.csv"),("selected","selected.csv"),
                                ("weights","weights.json"),("source","source.csv"))}
    if version=="81":
        for k,src,parts,num in (("generator","generation81a",6,360),
                ("residual","residual81a",6,816),("polar","spectra82a",10,720)):
            rows=merge([home/src/f"summary{i}.csv" for i in range(parts)])
            assert len(rows)==num,(k,len(rows),num)
            add(k,rows)
        refs.update(proxy=home/"summary84a/summary.csv",gate=home/"summary84a/decision.csv",
             witnesses=home/"compare85a/diagnostics.csv",checks=home/"sanity83b/checks.csv",
             verify=home/"verify84a/verify.csv",retained=home/"verify84a/retained.csv")
    else:
        assert ar.stamp(prefix/"cache.csv")==model["cache"]
        refs.update(cache=prefix/"cache.csv")
        if version in ("91","111","113","117","118"):
            assert ar.stamp(prefix/"pairs.csv")==model["pairs"]
            refs.update(pairs=prefix/"pairs.csv",checks=home/f"sanity{version}a/checks.csv")
        if version in ("117","118"):
            assert ar.stamp(prefix/"anchors.csv")==model["anchors"]
            refs.update(anchors=prefix/"anchors.csv")
    for k,f in refs.items():
        dest=root/(k+f.suffix)
        ar.write(dest,f.read_bytes())
        names.append(dest.name)
    archive(home,root,names,"pack"+version+"_")


if __name__=="__main__":
    dest,path,key,version=sys.argv[1:]
    collect(Path(path),Path(dest),key,version)
