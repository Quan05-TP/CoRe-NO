"""Scores, propagation and budget checks. Only the released H29 here."""
import json,csv
import numpy as np
from reach33 import depth
from aperture32 import data as D,gaussian as G
from . import study


def released(folder,y,clock):
    a=np.empty_like(y)
    out=[]
    with np.load(folder.with_suffix(".npz"),allow_pickle=False)as z:
        for k,(ix,q),g in D.reports((np.arange(len(y)),y)):
            v=z[clock+"Released"+k]
            assert v.shape==(len(ix),160)and np.isfinite(v).all()
            a[ix]=v
            out.append(G.stats(q[:,D.I.CORE],v[:,D.I.CORE]))
    return out,list(depth.assess(y,a))


def collect(src,folder,written=None):
    clocks=[]
    scores=[]
    phase=[]
    same={}
    with np.load(src/"releasedstrip.npz")as z:y=z["y"]
    for path in sorted(folder.glob("*.csv")):
        style,seed=path.stem.split("_")
        seed=int(seed)
        meta=json.loads(path.with_suffix(".json").read_bytes())
        rows=list(csv.DictReader(path.open()))
        assert meta["draw"]==same.setdefault(seed,meta["draw"])
        assert meta["seed"]==seed and meta["average"]
        for name,(step,t)in meta["used"].items():
            assert [step,t]in meta["history"]
            if name=="time":
                assert t<=meta["limit"]and meta["history"][step//meta["quantum"]][1]>meta["limit"]
            else:assert step==(meta["fixed"]if name=="fixed"else int(name[4:]))
            head=dict(model=style,seed=seed,budget=name,steps=step,seconds=t)
            clocks.append(dict(**head,**{k:meta[k]for k in
                 ("parameters","size","profile","draw","setup","init","limit","batch","lr","fixed")}))
            actual,p=released(path,y,name)
            phase.extend(dict(**head,**j)for j in p)
            sub=[j for j in rows if j["split"]=="Released"and j["budget"]==name]
            assert len(sub)==len(actual)==7
            np.testing.assert_allclose([v["skill"]for v in actual],
                            [float(v["skill"])for v in sub],atol=.0001)
        scores.extend(rows)
    if written:
        written.mkdir(parents=True,exist_ok=True)
        for kind,data in zip(("clocks","scores","phase"),(clocks,scores,phase)):
            G.save(written/(kind+".csv"),data)
    return scores,phase,clocks
