"""Audit the H32 reservation from headers and commitments, without scores.

The curator uses byte hashes to verify file identities. The manifest
does not contain any field value or reveal any prediction.
"""
import json
from pathlib import Path
import numpy as np
from observatory.h15.ranges import sha,write
from . import archive,tide
from inverse29.sampling import SITES

PRESSURE=("Wave-Layer","Wave-Gauss")
KEYS=dict(Smoke=tuple(f"Smoke{k}"for k in archive.FILES),
          Star=tuple(f"Star{k}_{start}_{z}"for k in (11,17,20)
                     for start in (12,45,78)for z in (24,48,72)),
          Tracer=tuple("Tracer"+str(k)for k in (0,1,2,3,4,5,7,8)),
          Buoyancy=tuple("Buoyancy"+str(k)for k in range(8)))
N=dict(Smoke=25,Star=4,Tracer=36,Buoyancy=36)
PANELS=PRESSURE+tuple(KEYS)


def read(p):
    return json.loads(p.read_bytes())


def digest(tab):
    return sha(json.dumps(tab,sort_keys=True,separators=(",",":"),allow_nan=False).encode())


def entries(root,panel):
    if panel in PRESSURE:
        base=root/"sealed"/panel
        for i in range(308):
            doc=read(base/"proof"/f"{i}.json")
            assert doc["global_id"]==i+7008
            assert doc["frame"]==(18 if panel==PRESSURE[0]else 13)
            x=base/"cache"/f"{i}.npz"
            y=base/"reference"/f"{i}.npz"
            assert sha(x.read_bytes())==doc["input"] and sha(y.read_bytes())==doc["response"]
            yield [panel+str(i+7008)],[panel+str(i+7008)],doc,[doc["initial"]],x
        return
    base=root/"records"
    for key in KEYS[panel]:
        doc=read(base/"index"/(key+".json"))
        assert doc["n"]==N[panel]==len(doc["ids"])
        assert doc["key"]==key and all(k.startswith(key+"_")for k in doc["ids"])
        times=np.asarray(doc["times"])
        assert times.shape==(N[panel],7) and np.all(np.diff(times,axis=1)>0)
        assert np.all(times==times[:1])
        facts=doc["facts"]
        if panel=="Star":
            group="Star"
            assert 400.<facts["radius"]<730.
            assert abs(np.diff(times)-8.).max()<.04
        elif panel=="Smoke":
            group=key
            assert len(facts["first"])==25
        else:
            group="TIDE"+str(facts["group"])
            first=tide.DATA[panel][-1][KEYS[panel].index(key)]
            assert facts["frames"]==list(range(first,first+7))
            assert len(facts["digests"])==7
            lo,hi=tide.DATA[panel][-3:-1]
            assert np.all((np.diff(times)>lo)&(np.diff(times)<hi))
        x=base/"observed"/(key+".npz")
        y=base/"sealed"/(key+".npz")
        assert sha(x.read_bytes())==doc["observed"] and sha(y.read_bytes())==doc["sealed"]
        yield doc["ids"],[group]*N[panel],doc,facts.get("first",[]),x


def inventory(root,panels=PANELS):
    panels=tuple(panels)
    ids=[]
    groups=[]
    table={}
    starts=set()
    for panel in panels:
        records=[]
        g=[]
        rows=[]
        for names,labels,meta,initial,x in entries(root,panel):
            assert len(initial)==len(set(initial)) and not starts.intersection(initial)
            starts.update(initial)
            rows.extend(names)
            g.extend(labels)
            records.append(meta)
        assert len(g)==len(rows)
        assert len(set(g))==dict(Star=1,Smoke=8,Tracer=8,Buoyancy=8).get(panel,308)
        table[panel]=dict(cases=len(g),groups=len(set(g)),records=len(records),
                          metadata=digest(records),order=digest([rows,g]))
        ids.extend(rows)
        groups.extend(g)
    assert len(ids)==len(set(ids))
    if panels==PANELS:assert len(ids)==1500 and len(set(groups))==634
    return dict(panels=table,order=digest([ids,groups]),cases=len(ids),
                groups=len(set(groups)),starts=len(starts),
                addresses=digest(SITES.tolist()))


def inputs(root,panel):
    # This interface is only for releasing a registered acquisition.
    i,j,t=SITES.T
    for names,labels,doc,initial,x in entries(root,panel):
        with np.load(x,allow_pickle=False)as z:
            if panel in PRESSURE:
                assert z["x"].shape==(13,20,20)
                v=z["x"][12+t,i,j][None]
            else:v=z["data"]
        assert v.dtype==np.float32 and v.shape==(len(names),333) and np.isfinite(v).all()
        yield names,labels,v


if __name__=="__main__":
    import sys
    inventory_data=inventory(Path(sys.argv[1]))
    write(Path(sys.argv[2]),inventory_data)
    print(inventory_data["cases"],inventory_data["groups"],inventory_data["order"])
