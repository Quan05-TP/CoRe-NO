"""Full comparator cardinality and both clustered gates, with synthetic scores."""
import numpy as np
import sys,tempfile
from pathlib import Path
from collections import defaultdict
from . import statistics67 as s,report67 as r
from .ledger67 import NAMES,SEEDS,RUNS,PANELS,table,TICKS


def verify():
    rng=np.random.default_rng(674109)
    speed={"fast":["Gradient"],"end":["Gradient+Back"]}
    meta={}
    for p in PANELS:
        meta[p]=[dict(group=i%36 if p=="Sphere"else (i//3 if p=="Source"else i),
              family=i%19 if p=="Sphere"else i%3)for i in range(RUNS[p])]
    seed,draw=s.weights(meta,21)
    assert np.allclose(seed.sum(1),1)
    assert np.array_equal(draw["Parameter"]["Channel"],draw["Seed"]["Channel"])
    assert (draw["Seed"]["Sphere"][:,0]==draw["Seed"]["Sphere"][:,36]).all()
    assert (draw["Parameter"]["Sphere"][:,0]==draw["Parameter"]["Sphere"][:,19]).all()
    assert (draw["Seed"]["Source"][:,0]==draw["Seed"]["Source"][:,2]).all()
    data=defaultdict(list)
    for track,tick,g in s.JOBS:
        config=dict(clock=tick,track=track,gap=g,views=(*s.VIEWS,*NAMES))
        rows=defaultdict(list)
        def add(b):return {k:str(v)for k,v in b.items()}
        for v in config["views"]:
            count=len(s.names(v,track))
            def sample(sets):
                a=rng.uniform(.9,1.,(sets,16,count,2))
                a[:,:,0]=.68 if track=="Packet"else 1.05
                if v=="decision":a[:,:,-1]=.01
                return a
            x=sample(4)
            a,b,c=s.evaluate(track,v,tick,g,x,speed,"Seed")
            b.extend(s.evaluate(track,v,tick,g,x,speed,"Parameter")[1])
            if track=="Packet":
                result=s.evaluate(track,v,tick,8 if g==14 else g,sample(1),speed,"Seed",True)
                for k,t in zip((a,b,c),result):k.extend(t)
            for kind,z in zip(("ranks","effects","seeds"),(a,b,c)):
                rows[kind].extend(add(q)for q in z)
            if v in s.VIEWS:
                for p,n in zip(PANELS,(36,26,3,2,8)):
                    if p=="Source"and track!="Packet":continue
                    for d in range(n+(19 if p=="Sphere"else 0)):
                        rows["influence"].append(add(dict(view=v,panel=p,clock=tick,track=track,deleted=d,
                             gap=8 if g==14 and p=="Source"else g,cluster="Seed")))
        r.coverage(config,speed,rows)
        for k,b in rows.items():data[k].extend(b)
    result,brief=r.assess(data)
    assert result["primary"]=={"Packet":True,"History":False}
    assert result["supporting"]==result["primary"]
    with tempfile.TemporaryDirectory()as d:
        for track in s.TRACKS:
            for k,b in data.items():
                f=Path(d)/(track+k+".csv")
                table(f,[v for v in b if v["track"]==track])
                print(f.name,len([v for v in b if v["track"]==track]),f.stat().st_size)
                assert f.stat().st_size<25000000
    print("both clustered gates and release coverage passed",len(brief),flush=True)


if __name__=="__main__":verify()
