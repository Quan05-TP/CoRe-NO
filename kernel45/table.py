"""Export every pilot including unfavorable settings. No test inputs."""
import csv
from pathlib import Path
import numpy as np
from . import screen as S


def gather(folder,models):
    rows=[]
    expected=None
    for s in S.SEEDS:
        hashes=set()
        for name,mode in models:
            p=folder/f"{name}_{mode}_{s}_8192.csv"
            with p.open()as f:
                reader=csv.DictReader(f)
                if expected is None:expected=reader.fieldnames
                assert reader.fieldnames==expected
                batch=list(reader)
            assert len(batch)==8
            assert {r["metric"] for r in batch}=={"risk","size","negative","oracleScale"}
            assert {r["clock"] for r in batch}=={"fixed","time"}
            for r in batch:
                assert (r["name"],r["mode"],int(r["seed"]))==(name,mode,s)
                hashes.add(r["draw"])
                assert (int(r["steps"])==8192 if r["clock"]=="fixed" else float(r["seconds"])<=48.)
                vals=np.array([float(r[k]) for k in S.LABELS])
                assert np.isfinite(vals).all()
                t=np.array([v.mean() for v in np.split(vals,np.cumsum(S.PARTS)[:-1])])
                np.testing.assert_allclose(t,[float(r[k])for k in S.FAMILIES])
                np.testing.assert_allclose(t.mean(),float(r["mean"]))
            rows+=batch
        assert len(hashes)==1
    return rows


def output(rows,path):
    with path.open("w",newline="")as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k:v if k in ("draw","seed","clock","name","mode","metric")
                          else format(float(v),".10g")for k,v in r.items()})


def summary(rows,models,metric="risk"):
    for clock in ("fixed","time"):
        print(clock,metric,flush=True)
        def vector(pair):
            a=[r for r in rows if (r["name"],r["mode"])==pair and r["clock"]==clock and r["metric"]==metric]
            assert [int(r["seed"])for r in a]==list(S.SEEDS)
            return np.array([[float(r[k]) for k in S.FAMILIES+("mean",)]for r in a])
        for key in models:
            x=vector(key)
            control=(key[0],"base")
            if control==key or control not in models:control=models[0]
            print(*key,*[f"{k:.5f}" for k in x.mean(0)],(x<vector(control)).sum(0).tolist(),flush=True)


BASIC=[("NoLong",m) for m in S.MASKS]+[("DensePolicy",m) for m in S.MASKS[:2]]


def report(folder,pairs=BASIC,file="sources.csv"):
    data=gather(folder,pairs)
    output(data,Path(__file__).with_name(file))
    summary(data,pairs)
    return data
