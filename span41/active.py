"""Reference controls and scoring, separate from the placement policies."""
from pathlib import Path
import csv,io
import time
import numpy as np
from . import selection as S,readouts as O


PROPOSAL="Adaptive"
NAMES=("Original","Inner","Spread","Volume","ConditionalVolume",
       "Pooled","Prior","Adaptive","Spectral","Pooled4","Adaptive4","Oracle")
NOISE=.001
RANDOM=100


def read(folder,role):
    keys=[k for k in O.D.specification() if k[0]==role]
    rec=[O.load(folder,k) for k in keys]
    assert len(keys)==27
    return keys,[x for x,z in rec],[z for x,z in rec]


def decide(model,x,name,cap):
    reader=S.Read(x)
    if name in ("Original","Inner","Spread"):
        seq=model.sensor.spatial(name)
        for i in seq:reader(i)
    else:
        seq=model.plan(x[:67].copy(),reader,name,cap)
    assert reader.queries==seq and len(seq)==len(set(seq))==8
    assert model.sensor.new[seq].sum()<=cap
    return list(map(int,seq))


def diagnostic(model,x,z,indices,noise,baseline):
    a=S.residual(z,indices,noise)
    b=a/baseline
    assert (b>=0.).all() and (b<=1.00005).all(),b
    return [float(model.sensor.new[indices].sum()),*a,*b]


def evaluate(model,key,x,z,random=RANDOM):
    sensor=model.sensor
    assert np.array_equal(sensor.prefix,z["prefix"]) and np.array_equal(sensor.pos,z["pos"])
    role,seed,ra,burn,nz,steps=key
    records=[]
    baseline={t:S.residual(z,[],t)for t in S.LEVELS}
    rng=np.random.default_rng(4179441)
    # Use the same bank of uniform random designs across all conditions.
    methods=dict()
    for name in NAMES:
        if name=="Oracle":
            impl=S.Planning([z],[x],NOISE)
            choice="Pooled"
        else:
            impl=model
            choice=name.rstrip("4")
        seq=decide(impl,x,choice,4 if name.endswith("4")else 8)
        methods[name]=[seq]
    methods["Uniform"]=[rng.choice(288,8,replace=False).tolist()for _ in range(random)]
    for name,designs in methods.items():
        for noise in S.LEVELS:
            m=np.mean([diagnostic(model,x,z,seq,noise,baseline[noise])for seq in designs],0)
            labels=" ".join(map(str,designs[0]))if len(designs)==1 else ""
            records.append(dict(role=role,seed=seed,Ra=int(ra),width=int(1200//nz),
                        steps=steps,noise=noise,method=name,draws=len(designs),picks=labels,
                        sites=20.+m[0],totalBefore=baseline[noise][0],worstBefore=baseline[noise][1],
                        totalAfter=m[1],worstAfter=m[2],ratio=m[3],worst=m[4]))
    return records


def validate_hidden(model,x,name="Adaptive"):
    first=decide(model,x,name,8)
    y=np.full_like(x,np.nan)
    y[:67]=x[:67]
    y[67+np.asarray(first)]=x[67+np.asarray(first)]
    assert first==decide(model,y,name,8)
    return True


def score(folder,role):
    assert role in (1,2)
    with S.threadpool_limits(1):
        assert S.test()
        train,exterior,tangents=read(folder,0)
        test,observed,matrices=read(folder,role)
        assert set(k[1]for k in train).isdisjoint(k[1]for k in test)
        model=S.Planning(tangents,exterior,NOISE)
        start=time.monotonic()
        records=[]
        for key,x,z in zip(test,observed,matrices):
            assert validate_hidden(model,x)
            records.extend(evaluate(model,key,x,z))
            print(key,len(records),round(time.monotonic()-start,2),flush=True)
        return records


def report(records):
    for noise in S.LEVELS:
        cases=[r for r in records if r["noise"]==noise]
        for name in NAMES+("Uniform",):
            rows=[r for r in cases if r["method"]==name]
            assert len(rows)==27
            m=lambda k:np.mean([r[k]for r in rows])
            print(noise,name,*[round(m(k),5)for k in ("sites","ratio","worst")])
        for other in ("Original","Inner","Spread","Pooled","Prior","Spectral","Uniform","Oracle"):
            a,b=[np.array([r["ratio"]for r in cases if r["method"]==name])for name in (PROPOSAL,other)]
            print("against",noise,other,int((a<b).sum()),round(100.*(1.-a.mean()/b.mean()),3))


def run(folder,role,path):
    rec=score(folder,role)
    assert len(rec)==27*len(S.LEVELS)*(len(NAMES)+1)
    report(rec)
    body=io.StringIO(newline="")
    w=csv.DictWriter(body,fieldnames=list(rec[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rec)
    raw=body.getvalue().encode()
    if path.exists():assert path.read_bytes()==raw
    else:path.write_bytes(raw)
