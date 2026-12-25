"""Local curator. Prepare exterior-only inputs, then wait for commitments."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile
import numpy as np
from continuum25 import acoustic as T
from . import plan as A

I,H,R = A.I,A.H,A.R


def keys():
    for j in range(96,144):
        yield f"Periodic{j:03}",11
    for j in range(360):
        yield f"Devito{j:03}",2
    for j in range(6):
        for k in range(16):
            yield f"Roll{j}{k:02}",4


def pressure(root,kind):
    i,j,t=I.sites()[I.arrays()[A.MODE]].T
    assert not (((i>=5)&(i<15)&(j>=5)&(j<15)).any())
    for k in A.PANELS[:2]:
        path=root.parent/"sealed"/k
        for offset in range(948,1236):
            r=json.loads((path/"proof"/f"{offset}.json").read_bytes())
            assert r["global_id"]==7008+offset and r["frame"]=={"Wave-Layer":18,"Wave-Gauss":13}[k]
            if kind=="observed":
                f=path/"cache"/f"{offset}.npz"
                assert H.checksum(f)==r["input"]
                with np.load(f,allow_pickle=False)as z:
                    a=z["x"]
                    assert z.files==["x"] and a.shape==(13,20,20)
                    v=a[12+t,i,j]
            else:
                f=path/"reference"/f"{offset}.npz"
                assert H.checksum(f)==r["response"]
                with np.load(f,allow_pickle=False)as z:
                    a=z["delta"]
                    assert z.files==["delta"] and a.shape==(6,10,10)
                    v=a[-4:,3:7,:].reshape(160)
            assert np.isfinite(v).all() and v.dtype==np.float32
            yield k+"-"+str(r["global_id"]),r,v[None]


def blocks(root, kind):
    from .sampling import INDICES
    cols=np.searchsorted(INDICES,I.arrays()[A.MODE])
    assert np.array_equal(INDICES[cols],I.arrays()[A.MODE])
    rows = {}
    data = []
    names = []
    initial = []
    assert kind in ("observed","sealed")
    for name,record,v in pressure(root,kind):
        initial.append(record["initial"])
        rows[name]=record
        names.append(name)
        data.append(v)
    for key,n in keys():
        r = json.loads((root/"index"/(key+".json")).read_bytes())
        assert r["key"] == key and r["n"] == len(r["ids"]) == n
        index = np.asarray(r["times"])
        assert index.shape == (n,7) and np.min(np.diff(index,axis=1))>0
        names.extend(r["ids"])
        if key.startswith("Periodic"):
            assert len(r["facts"]["first"]) == n
            initial.extend(r["facts"]["first"])
        for stage in ("observed","sealed"):
            f = root/stage/(key+".npz")
            assert H.checksum(f)==r[stage]
        with np.load(root/kind/(key+".npz"),allow_pickle=False) as z:
            assert z.files == ["data"]
            a = z["data"]
        assert a.shape == (n,333 if kind=="observed" else 160)
        if kind=="observed":a=a[:,cols]
        assert a.dtype == np.float32 and np.isfinite(a).all()
        data.append(a)
        rows[key] = r
    assert len(set(names)) == len(names) == A.N
    assert len(set(initial)) == len(initial) == 1104
    assert all(all(r.startswith(k.replace('DevitoIn','Devito').replace('DevitoOut','Devito')) for r in names[sl]) for k,sl in A.CUT.items())
    assert len(set(rows[k]["facts"]["model"]for k in rows if k.startswith("Devito")))==42
    model=[rows[f"Devito{j:03}"]["facts"]["model"]for j in range(360)]
    assert [j for j,x in enumerate(model)if x!=model[j-1]]==list(A.MODELS)
    for j in range(360):
        h=rows[f"Devito{j:03}"]["facts"]
        assert h["band"]==("3-12Hz","3-6Hz")[j%2]
        assert h["slice"]==rows[f"Devito{j^1:03}"]["facts"]["slice"]
        assert h["split"]==("test_in_dist" if j<200 else "test_out_dist")
    for j,(a,b)in enumerate(zip(A.BOUNDARY,A.BOUNDARY[1:])):
        start=[rows[f"Roll{j}{s:02}"]["facts"]["index"]for s in range(16)]
        assert start[0]==a and start[-1]+7==b and min(np.diff(start))>=7
    return np.concatenate(data), rows


def prepare(base, manifest, archive):
    A.check()
    x,rows = blocks(base/"records", "observed")
    first={q for k,r in rows.items() if k.startswith("Periodic") for q in r["facts"]["first"]}
    for source in (base.parent/"CoReNO-H26"/"dev"/"sources27",base.parent/"CoReNO-H28"):
        before={q for f in (source/"records"/"index").glob("Periodic*.json")
                for q in json.loads(f.read_bytes())["facts"]["first"]}
        assert len(before)==528 and first.isdisjoint(before)
        first.update(before)
    assert len(first)==1584
    chains=base/"chains.json"
    assert H.checksum(chains)=="2ae35a91d46c5c196af295bf4cbba236269be07cfe4d22de2a5d5d578771de56"
    assert tuple(json.loads(chains.read_bytes())["boundaries"])==A.BOUNDARY
    evidence = H.receipt(manifest/"records.json", rows)
    x = np.ascontiguousarray(x[A.ORDER])
    folder = base/"external29"
    obs = A.Q.store(folder/(A.MODE+".npy"),x)
    record = dict(count=A.N, source=evidence, arrays={A.MODE:obs},
                  positions=I.tag(I.arrays()[A.MODE]), order=I.tag(A.ORDER.astype("<i8")))
    public = H.receipt(folder/"locked.json",record)
    assert H.receipt(manifest/"locked.json",record)==public
    assert np.array_equal(x,A.matrix(base,public))
    if not archive.exists():
        with zipfile.ZipFile(archive,"x",8) as z:
            for name in (A.MODE+".npy","locked.json"):
                z.write(folder/name,name)
    digest = H.checksum(archive)
    assert A.transfer(archive,base,public,digest)==obs["array"]
    print("release",public,digest,archive.stat().st_size,flush=True)
    native = I.tag(x)
    x = A.transform(x)
    T.run(x,A.MODE,base/"trace29")
    local = dict(source=evidence,public=public,archive=digest,input=I.tag(x),native=native,
                 trace={k:H.checksum(base/"trace29"/(A.MODE+"_"+k+".npz")) for k in A.TRACES})
    pin = H.receipt(manifest/"local.json",local)
    print("forecast references",pin,flush=True)


def targets(base, manifest, commitment, pin, archive):
    from . import audit
    doc = R.locked(commitment,pin)
    audit.check(doc)
    local = R.locked(manifest/"local.json",doc["local"])
    assert local["public"]==doc["public"] and local["input"]==doc["input"]
    obs = R.locked(manifest/"locked.json",local["public"])
    assert obs["source"]==local["source"] and obs["arrays"][A.MODE]["array"]==local["native"]
    y,records = blocks(base/"records","sealed")
    assert records==R.locked(manifest/"records.json",local["source"])
    files = {}
    for k,h in local["trace"].items():
        f = base/"trace29"/(A.MODE+"_"+k+".npz")
        assert H.checksum(f)==h
        with np.load(f,allow_pickle=False) as z:
            assert str(z["mode"]) == A.MODE and str(z["input"]) == doc["input"]
            assert str(z["arm"])==k and float(z["seconds"])>0
            files[k] = z["output"][A.RESTORE].astype(float)
    assert np.isfinite(y).all() and y.shape == (A.N,160)
    files.update(target=y,commitment=pin,local=doc["local"])
    if not archive.exists():
        with archive.open("xb") as fp:
            np.savez_compressed(fp,**files)
    with np.load(archive,allow_pickle=False) as u:
        assert set(u.files)==set(files)
        assert all(np.array_equal(u[k],v) for k,v in files.items())
    print("response release",H.checksum(archive),archive.stat().st_size,flush=True)


if __name__ == "__main__":
    cmd,base,proof,*extra = sys.argv[1:]
    if cmd=="inputs":
        prepare(Path(base),Path(proof),Path(extra[0]))
    elif cmd=="targets":
        targets(Path(base),Path(proof),Path(extra[0]),extra[1],Path(extra[2]))
    else:
        raise ValueError(cmd)
