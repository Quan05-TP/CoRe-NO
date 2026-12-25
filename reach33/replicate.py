"""Rebuild only H33 development from public H29 archives and H32 sources."""
from pathlib import Path
import sys,csv,json,shutil
import numpy as np
from threadpoolctl import threadpool_limits
from aperture32 import data as D,gaussian as G,sound,shot
from inverse29 import plan as A
from . import widths,aperture,contrast,classical,depth,study,value

FIRST=("Direct","Transport","H31SymWide","Prior","Free",
        "H31LiftNative","NoDistance","NoClock","NoResidual","Uncoupled",
        "Diagonal","NoSource","Plain","Frozen","H31DynamicCouple",
        "H31March","H31PastWideDirect","Regress")
FAST=("Pencil","Skip","PlainDirect","Read","NoFront",
        "Axial","Timeless","Permute","Affine","Response",
        "Fixed","Wide","Balanced")
REPEAT=("Regress","Direct","Transport","Pencil","H31March",
        "H31SymWide","H31LiftNative","NoDistance","NoClock","NoResidual",
        "Skip","PlainDirect","Read","Permute","NoFront",
        "Timeless","H31PastWideDirect")
CONF=("Direct","Transport","H31March","H31SymWide","H31LiftNative",
        "H31PastWideDirect")
COHORTS=(("trials",FIRST,study.SEEDS[:1]),("modes",FAST,study.SEEDS[:1]),
         ("recheck",REPEAT,study.SEEDS[1:]))


def historical(d33,d32,b29):
    z=np.load(d32/'history.npz')
    x=z['x'][:,D.FIXED]
    f=np.load(b29/'external29/Thermal1Now.npy')
    assert np.array_equal(x[A.ORDER],f)
    vals=[]
    for label in ("Trace","TraceJ0","Hold"):
        if label=="Hold":pr=np.zeros_like(z["y"])
        else:
            q=np.load(b29/("trace29/Thermal1Now_"+label+".npz"))
            assert q["input"]==D.I.tag(A.transform(f))
            pr=q["output"][A.RESTORE[:A.N]]
        for k,(p,y),g in D.reports((pr,z["y"])):
            row=dict(model=label,panel=k,**G.stats(y,p))
            vals.append(row)
        print(label,*[round(float(r["skill"]),2)for r in vals[-7:]])
    G.save(d33/"historical.csv",vals)


def generate(root):
    for k,law in enumerate(("Layer","Gauss")):
        dest=root/(law+"Study.npz")
        if not dest.is_file():sound.simulate(dest,3310001+2000*k,k==0,512,sides=(80,100,120,140))
    dest=root/"ShotStudy.npz"
    if not dest.is_file():shot.simulate(dest,3316049,256)
    for name,seed,n in [("Study",3317127,24),("Cal",3318927,8)]:
        f=root/("Width"+name+".npz")
        if not f.exists():widths.make(f,seed,batches=n)


def train(root,older,old):
    for k,models,seeds in COHORTS:
        study.run(root,older,root/k,models,seeds=seeds,steps=8192,cap=32.,batch=32)
    historical(root,older,old)
    classical.run(root,older,root/"classical")
    value.run(root,older,root/"trials",root/"value.csv",CONF,trees=48)
    aperture.run(old,root/"crop")
    for k,models,seeds in COHORTS:
        contrast.predictions(root/"crop",root/k,root/(k+"crop.csv"))
    depth.run(old,older,root,folders=("trials","modes"),device="cpu")
    depth.run(old,older,root,folders=("recheck",),device="cuda")


def read(path):
    with path.open()as f:
        return list(csv.DictReader(f))


def collect(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    draws={}
    fits=[]
    clocks=[]
    crops=[]
    phases=[]
    for k,models,seeds in COHORTS:
        crop=read(root/(k+"crop.csv"))
        phase=read(root/(k+"phase.csv"))
        crops.extend(crop)
        phases.extend(phase)
        for name in models:
            for seed in seeds:
                f=root/k/(name+"_"+str(seed)+".csv")
                h=json.loads(f.with_suffix(".json").read_bytes())
                assert h["seed"]==seed and h["size"]==[65536,24576,55296]
                assert h["draw"]==draws.setdefault(seed,h["draw"])
                assert h["used"]["time"][1]<=32. and h["used"]["fixed"][0]==8192
                row=dict(model=name,seed=seed)
                row.update({s:h[s]for s in ("parameters","limit","batch","fixed","lr","setup","init","draw")})
                rows=read(f)
                assert len(rows)==98
                for b in ("time","fixed"):
                    r=[u for u in rows if u["budget"]==b]
                    assert len({(u["panel"],u["split"])for u in r})==49
                    for u in r:
                        assert u["model"]==name and int(u["seed"])==seed
                        assert int(u["steps"])==h["used"][b][0]
                        assert np.isfinite(float(u["skill"]))
                    for tab,number,col in ((crop,8,"arm"),(phase,35,"model")):
                        v=[u for u in tab if u["budget"]==b and int(u["seed"])==seed and u[col]==name]
                        assert len(v)==number and all(np.isfinite(float(u["skill"]))for u in v)
                    row[b+"Steps"],row[b+"Seconds"]=h["used"][b]
                clocks.append(row)
                fits.extend(rows)
    assert len(clocks)==65 and len(set(draws.values()))==3
    G.save(dest/"scores.csv",fits)
    G.save(dest/"clocks.csv",clocks)
    G.save(dest/"crops.csv",crops)
    G.save(dest/"phase.csv",phases)
    numerics=[]
    for key in ("FullAKR","Nystrom","Ridge"):
        a=root/"classical"/(key+".csv")
        meta=json.loads(a.with_suffix(".json").read_bytes())
        numerics.extend(dict(**u,**meta)for u in read(a))
    assert len(numerics)==147
    G.save(dest/"numerics.csv",numerics)
    for file in ("value.csv","historical.csv"):shutil.copyfile(root/file,dest/file)
    print("fits",len(clocks),"scores",len(fits),"crops",len(crops),"phase",len(phases))


def run(root,older,old,dest):
    root.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(1):
        generate(root)
        train(root,older,old)
        collect(root,dest)
        from .paired import score
        score(root,older,dest/"paired.csv")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
