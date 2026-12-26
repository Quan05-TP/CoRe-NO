"""Byte-only preflight and a separate step for releasing exterior data."""
from pathlib import Path
import json, re
import numpy as np
from pulse38 import inventory as prior
from . import prepare as P

T = P.T
HOME = Path(__file__).resolve().parent
PATH = HOME / "records.json"
COUNT = 15480


def keyset():
    for j in P.ROOMS:
        yield f"Room{j:03}", "Room"
    for ra in P.RA:
        for seed in P.SEEDS:
            yield T.label(ra,seed), "Benard"+str(ra)


def older(old_rooms):
    for i in range(32):
        yield P.read(old_rooms/"index"/f"Room{i:03}.json")
    for name in ("records","temperature"):
        for k,r in P.read(HOME.parent/"pulse38"/(name+".json"))["records"].items():
            if k.startswith(("Room","Benard")):
                yield r


def validate(folder, k):
    doc = P.read(folder/"index"/(k+".json"))
    assert doc["key"] == k
    for part in ("sealed","observed"):
        assert prior.digest(folder/part/(k+".npz")) == doc[part]
    return doc


def audit(tree, folder, old_rooms, dest=PATH):
    previous = list(older(old_rooms))
    assert len(previous) == 64+36
    roomids = {r["facts"]["idx"] for r in previous if r["key"].startswith("Room")}
    assert roomids == set(range(1000,1064))
    oldstarts = {r["facts"]["digest"] for r in previous if r["key"].startswith("Benard")}
    assert len(oldstarts) == 36
    refs = {T.label(ra,i):(h,ra,i) for _,h,ra,i in P.starts(tree)}
    assert len(refs) == 72
    names = set()
    taken = {r["observed"] for r in previous}
    docs, totals = {}, {}
    for key, panel in keyset():
        doc = validate(folder, key)
        facts = doc["facts"]
        if panel == "Room":
            i = int(key[4:])
            times, ids = prior.ages(key,panel,i,facts)
            assert facts["idx"] not in roomids
            roomids.add(facts["idx"])
            assert len(ids) == 160
            assert all(o>0 and n>0 and o+n<=P.A.SPA and re.fullmatch("[0-9a-f]{64}",s)
                       for o,n,s in facts["digests"])
        else:
            h,ra,i = refs[key]
            assert facts == dict(source=T.B.SOURCE,group=i,ra=ra,dt=T.DT,
                                   size=list(T.SIZE),blob=h,digest=facts["digest"])
            assert re.fullmatch("[0-9a-f]{64}",facts["digest"])
            assert facts["digest"] not in oldstarts
            oldstarts.add(facts["digest"])
            ids, times, _, _ = zip(*T.layout(ra,i))
            assert len(ids) == 135
        assert doc["times"] == np.asarray(times).tolist()
        assert doc["ids"] == list(ids) and len(ids)==doc["n"]==len(set(ids))
        assert not names.intersection(ids) and doc["observed"] not in taken
        names.update(ids)
        taken.add(doc["observed"])
        totals[panel] = totals.get(panel,0) + len(ids)
        docs[key] = doc
    assert len(names)==COUNT and len(docs)==108
    assert totals=={"Room":5760,**{"Benard"+str(ra):3240 for ra in P.RA}}
    assert roomids==set(range(1000,1100)) and len(oldstarts)==108
    data = dict(records=docs,windows=COUNT,totals=totals)
    raw = (json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
    if dest.is_file():
        assert dest.read_bytes()==raw
    else:
        with dest.open("xb") as f:
            f.write(raw)
    print("verified",len(docs),totals,prior.digest(dest),flush=True)


def checks(folder):
    pins={"records.json":prior.digest(PATH)}
    records=P.read(PATH)["records"]
    assert set(records)=={key for key,p in keyset()}
    names=[]
    for key,panel in keyset():
        doc=records[key]
        assert validate(folder,key)==doc
        g=doc["facts"]["group"]
        for idx in doc["ids"]:
            names.append((panel,idx,str(g)))
    assert len(names)==len(set(z[1]for z in names))==COUNT
    return pins,np.asarray(names)


def order():
    return np.random.default_rng(41181359).permutation(COUNT)


def release(folder,dest):
    from relay35 import guard as G
    pins,names=checks(folder)
    parts=[]
    for k,panel in keyset():
        with np.load(folder/"observed"/(k+".npz"),allow_pickle=False)as z:
            a=z["data"]
        assert a.shape[1]==333
        parts.append(a[:,G.D.FIXED])
    x=np.ascontiguousarray(np.concatenate(parts)[order()])
    assert x.shape==(COUNT,75) and x.dtype==np.float32 and np.isfinite(x).all()
    dest.mkdir(parents=True,exist_ok=True)
    G.save(dest/"readings.npy",x)
    return dict(inventories=pins,order=G.H.digest(names.tolist()),
          locations=G.H.digest(G.addresses().tolist()),file=G.tag(dest/"readings.npy"),
          array=G.digest(x),shape=list(x.shape),mode=G.MODE)
