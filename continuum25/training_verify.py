"""Verify the receipts of every A800 checkpoint before scoring."""
from pathlib import Path
import json,sys,zipfile
import numpy as np
from . import trial as T, handoff as H, measure as A
from .tune_check import diagnostic, clock
I=T.I


def validate(d,item,j,i):
    u,a,s=item
    assert (d["mode"],d["arm"],d["seed"],d["slot"],d["index"])==(*item,j,i)
    assert "A800"in d["device"]and d["code"]==H.TRAIN and d["peak"]>0
    assert set(d["checks"])==set(d["weights"])==set(T.BUDGETS)
    assert all(len(h)==64 for h in d["weights"].values())
    c=d["clock"]
    clock(c,T.LIMIT)
    assert c["seed"]==s and c["fixed"]==T.FIXED and c["maximum"]==T.MAXIMUM
    assert c["batch"]==T.BATCH and c["quantum"]==T.M.QUANTUM
    assert 0<c["init"]<=c["setup"]<c["history"][0][1]
    assert c["history"][-1][1]<d["end"]-d["start"]+.1
    meta=d["source"]
    assert set(meta)==set(I.FAMILIES)|{"positions"}
    assert meta["positions"]==I.tag(I.arrays()[u])
    for k in I.FAMILIES:
        shape,h=meta[k]
        n=8*1408*(80 if k=="plume"else 128)
        assert shape==[n,4,235]and len(h)==64
    return A.ident(json.dumps(meta,sort_keys=True).encode())


def verify(path,out,pin):
    assert H.checksum(path)==pin
    expected={"train/"+T.filename(out,*q).name:(q,j,i)
              for j in range(8)for i,q in enumerate(T.jobs(j))}
    assert len(expected)==704
    sensors=[]
    probes=[]
    timings=[]
    manifests=[]
    streams={}
    refs={}
    starts={}
    sizes={}
    with zipfile.ZipFile(path)as z:
        keys=set(z.namelist())
        assert len(keys)==len(z.namelist())and z.testzip()is None
        assert {v for v in keys if v.startswith("train/")}==set(expected)
        for name,(q,j,i)in expected.items():
            raw=z.read(name)
            d=json.loads(raw)
            u,a,s=q
            r=validate(d,q,j,i)
            c=d["clock"]
            assert streams.setdefault(s,c["draw"])==c["draw"]
            assert refs.setdefault(u,r)==r
            assert starts.get(j,0.)<=d["start"]+.1
            starts[j]=d["end"]
            assert sizes.setdefault((u,a),c["parameters"])==c["parameters"]
            key=dict(mode=u,arm=a,seed=s,slot=j,index=i)
            manifests.append(dict(**key,model_time=d["weights"]["time"],model_fixed=d["weights"]["fixed"],
                    sha=A.ident(raw),source=r,draw=c["draw"],version=d["version"],cuda=d["cuda"]))
            for b in T.BUDGETS:
                probes.append(dict(**key,budget=b,**diagnostic(d["checks"][b])))
                n,t=c["used"][b]
                timings.append(dict(**key,budget=b,steps=n,examples=n*T.BATCH*4*3,
                              seconds=t,params=c["parameters"],setup=c["setup"],
                              init=c["init"],wall=d["end"]-d["start"],peak=d["peak"]))
        for j in range(8):
            data=z.read("sample/meter%d.csv"%j).decode().splitlines()
            v=[t for t in data if not t.startswith("miss")]
            x=np.array([t.split(",")for t in v],float)
            assert x.shape[1]==5 and (x[:,1]==j%4).all()
            sensors.append(dict(slot=j,samples=len(x),missing=len(data)-len(x),
                            mean_util=x[:,2].mean(),median_util=np.median(x[:,2]),
                            low_util=(x[:,2]<60).mean(),max_MiB=x[:,3].max(),W=x[:,4].mean()))
    assert len(set(streams.values()))==8 and len(refs)==2
    out.mkdir(exist_ok=True,parents=True)
    for k,v in (("identity",manifests),("timing",timings),("probes",probes),("telemetry",sensors)):
        A.table(out/(k+".csv"),v)
    (out/"archive.sha256").write_text(pin+"  "+path.name+"\n",encoding="utf8")
    print("verified",len(manifests),len(probes),len(streams),len(sensors))
    for b in T.BUDGETS:
        t=[r for r in timings if r["budget"]==b]
        print(b,[(k,np.round(np.percentile([r[k]for r in t],[0,50,100]),4))for k in ("steps","seconds")])
    print("mean util",np.mean([s["mean_util"]for s in sensors]))


if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
