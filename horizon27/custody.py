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
    yield from ((f"Periodic{j:03}", 11) for j in range(48))
    yield "HamburgRa1e8", 9
    yield "HamburgRa1e9", 3
    yield "Spectral", 19
    yield "Infrared", 1339
    for c in (3,4):
        yield from ((f"Maze{c}_{j:03}", 1) for j in range(100))


def blocks(root, kind):
    rows = {}
    data = []
    names = []
    initial = []
    for key,n in keys():
        r = json.loads((root/"index"/(key+".json")).read_bytes())
        assert r["key"] == key and r["n"] == len(r["ids"]) == n
        index = np.asarray(r["times"])
        assert index.shape == (n,7) and np.min(np.diff(index,axis=1))>0
        names.extend(r["ids"])
        if key.startswith(("Periodic","Maze")):
            assert len(r["facts"]["first"]) == n
            initial.extend(r["facts"]["first"])
        for stage in ("observed","sealed"):
            f = root/stage/(key+".npz")
            assert H.checksum(f)==r[stage]
        with np.load(root/kind/(key+".npz"),allow_pickle=False) as z:
            assert z.files == ["data"]
            a = z["data"]
        assert a.shape == (n,75 if kind=="observed" else 160)
        assert a.dtype == np.float32 and np.isfinite(a).all()
        data.append(a)
        rows[key] = r
    assert len(set(names)) == len(names) == A.N
    assert len(set(initial)) == len(initial) == 728
    assert all(all(r.startswith(k) for r in names[sl]) for k,sl in A.CUT.items())
    return np.concatenate(data), rows


def prepare(base, manifest, archive):
    A.check()
    x,rows = blocks(base/"records", "observed")
    evidence = H.receipt(manifest/"records.json", rows)
    x = np.ascontiguousarray(x[A.ORDER])
    folder = base/"external27"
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
    T.run(x,A.MODE,base/"trace27")
    local = dict(source=evidence,public=public,archive=digest,input=obs["array"],
                 trace={k:H.checksum(base/"trace27"/(A.MODE+"_"+k+".npz")) for k in A.TRACES})
    pin = H.receipt(manifest/"local.json",local)
    print("forecast references",pin,flush=True)


def targets(base, manifest, commitment, pin, archive):
    from . import audit
    doc = R.locked(commitment,pin)
    audit.check(doc)
    local = R.locked(manifest/"local.json",doc["local"])
    assert local["public"]==doc["public"] and local["input"]==doc["input"]
    obs = R.locked(manifest/"locked.json",local["public"])
    assert obs["source"]==local["source"]
    y,records = blocks(base/"records","sealed")
    assert records==R.locked(manifest/"records.json",local["source"])
    files = {}
    for k,h in local["trace"].items():
        f = base/"trace27"/(A.MODE+"_"+k+".npz")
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
