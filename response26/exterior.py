"""Verify public inputs and previously committed splits without reading responses."""
from pathlib import Path
import sys, json, hashlib, zipfile
import numpy as np
from . import material as Q
I,H = Q.I,Q.H
WAVE = ("Wave-Layer","Wave-Gauss")
PANEL = (*WAVE,"Square")
WINDOWS = (384,384,176)
COUNTS = (384,384,22)
OFFSETS = range(1620,2004)
CORE = I.CORE.copy()
PUBLIC = Q.PUBLIC
ORDER = np.random.default_rng(243735116).permutation(PUBLIC)
RESTORE = np.argsort(ORDER)
CUT = {n:slice(sum(WINDOWS[:j]),sum(WINDOWS[:j+1])) for j,n in enumerate(PANEL)}


def inspect(folder,name,i):
    file = folder/"proof"/f"{i}.json"
    q = json.loads(file.read_bytes())
    x = folder/"cache"/f"{i}.npz"
    if H.checksum(x) != q["input"] or len(q["response"]) != 64:
        raise ValueError((folder,i))
    if name in WAVE:
        assert q["global_id"] == i+7008 and 8628 <= i+7008 <= 9011
        assert q["frame"] == (18 if name==WAVE[0] else 13)
        assert sum(p[1] for p in q["parts"]) == q["frame"]+3
        group = q["initial"]
    else:
        from .square import CONDITIONS,SEQUENCE,REV
        assert q["key"]==CONDITIONS[i//8] and q["block"]==i%8
        assert q["start"] == int(SEQUENCE[i%8,0]) and REV in q["url"]
        assert len(q["stamps"])==15 and np.all(np.diff(q["stamps"])>0.)
        group = q["key"]
    with np.load(x,allow_pickle=False) as z:
        assert z.files==["x"]
        a = z["x"]
    assert a.shape==(13,20,20) and a.dtype==np.float32 and np.isfinite(a).all()
    assert not a[:,5:15,5:15].any()
    return a,dict(panel=name,id=i,proof=H.checksum(file),group=group,
                  initial=q["initial"],input=q["input"],response=q["response"])


def contract(root):
    # No labels or case IDs in the inference folder. A single public
    # permutation precedes a second shuffle over the intervention bank.
    receipts, projected = [], []
    indices = np.stack([I.arrays()[m] for m in H.MODES])
    g = I.sites()[indices]
    assert g.shape == (2,75,3)
    assert np.array_equal(g[0,:16],g[1,:16])
    assert not (((g[:,:,:2]>=5)&(g[:,:,:2]<15)).all(-1)).any()
    for j,name in enumerate(PANEL):
        folder = root/"sealed"/name
        ids = OFFSETS if name in WAVE else range(WINDOWS[j])
        for i in ids:
            a,r = inspect(folder,name,i)
            projected.append(a[12+g[...,2],g[...,0],g[...,1]])
            receipts.append(r)
        assert len(set(r["group"] for r in receipts[CUT[name]])) == COUNTS[j]
    assert len(set(r["initial"] for r in receipts)) == len(receipts) == PUBLIC
    x = np.asarray(projected)
    assert x.shape==(PUBLIC,2,75) and np.array_equal(x[:,0,:16],x[:,1,:16])
    src = H.receipt(root/"records26.json",dict(panels=PANEL,windows=WINDOWS,rows=receipts))
    folder = root/"external26"
    arrays = {m:Q.store(folder/(m+".npy"),np.ascontiguousarray(x[ORDER,j]))
              for j,m in enumerate(H.MODES)}
    record = dict(count=PUBLIC,source=src,arrays=arrays,pilot=I.tag(x[ORDER,0,:16]),
                  positions={m:I.tag(indices[j]) for j,m in enumerate(H.MODES)})
    return H.receipt(folder/"locked.json", record)


def archive(folder,file,pin):
    names = sorted([m+".npy" for m in H.MODES]+["locked.json"])
    assert H.checksum(folder/"locked.json")==pin
    if not file.exists():
        with zipfile.ZipFile(file,"x",8,compresslevel=3)as z:
            for name in names:
                z.write(folder/name,name)
    load(file,folder,pin,H.checksum(file))
    return H.checksum(file)


def load(file,folder,pin,digest):
    assert H.checksum(file)==digest
    folder.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(file)as z:
        assert sorted(z.namelist())==sorted([m+".npy" for m in H.MODES]+["locked.json"])
        assert z.testzip() is None
        assert hashlib.sha256(z.read("locked.json")).hexdigest()==pin
        for name in z.namelist():
            value=z.read(name)
            f=folder/name
            if not f.exists():
                with f.open("xb")as w:
                    w.write(value)
            assert f.read_bytes()==value
    size = Q.PUBLIC if folder.name=="external26" else Q.SIGNED
    x,y = [Q.masked(folder,m,pin,size) for m in H.MODES]
    assert np.array_equal(x[:,:16],y[:,:16])
    return x.shape


if __name__=="__main__":
    root=Path(sys.argv[1])
    pin=contract(root)
    out=Path(sys.argv[2])/("External26"+pin[:10]+".zip")
    print(pin,out,archive(root/"external26",out,pin))
