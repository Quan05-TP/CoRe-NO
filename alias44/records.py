"""Sealed experiment receipts. Standard library and NumPy only."""
import hashlib,io,json,zipfile,time,os
from pathlib import Path
import numpy as np
from . import protocol as A

def sha(data):
    return hashlib.sha256(data).hexdigest()


def checksum(path):
    h=hashlib.sha256()
    with path.open("rb")as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def pin(obj):
    return sha(encode(obj))


def read(f):return json.loads(f.read_bytes())


def digest(h):
    assert type(h)==str and len(h)==64 and all(x in "0123456789abcdef" for x in h)
    return h


def save(dest,items):
    with io.BytesIO()as buf:
        with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED)as z:
            for k,v in sorted(items.items()):
                assert ".."not in k and not k.startswith("/")
                z.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED)
        val=buf.getvalue()
        if dest.is_file():assert dest.read_bytes()==val
        else:dest.write_bytes(val)


def unpack(dest,expected,keys):
    assert checksum(dest)==expected
    with zipfile.ZipFile(dest)as z:
        assert sorted(keys)==sorted(z.namelist())and z.testzip()is None
        return {k:z.read(k)for k in keys}


def put(p,raw):
    if p.is_file():
        assert checksum(p)==sha(raw)
        return
    q=p.with_suffix(p.suffix+str(os.getpid())+".part")
    q.write_bytes(raw)
    os.replace(q,p)


def forecasts(root,slot,name,clock):
    key=str(slot)+"/"+name+"_"+clock if slot>=0 else "static/"+name
    return root/"out"/key


def schema(name,n):
    modes=A.columns(name)if name in A.MODELS else ("Only",)
    k=len(modes)
    dims={"pred":((k,n,16),"float32")}
    if name in A.JOINT:
        dims["layout"]=((k,n),"uint8")
        dims["confidence"]=((k,n,2),"float32")
        dims["value"]=((n,6),"float32")
    return dims


def validate(data,name,n):
    dims=schema(name,n)
    assert set(data)==set(dims)
    for k,(shape,dtype)in dims.items():
        v=data[k]
        assert v.shape==shape and v.dtype==np.dtype(dtype)and np.isfinite(v).all(),(name,k,v.shape,v.dtype)
    if name in A.JOINT:
        j=data["layout"]
        assert j.max()<4
        if name in A.FEATURED:
            idx=A.REGULAR.index
            act=np.array([data["value"][:,0]>0,data["value"][:,5]<0],int)
            assert np.array_equal(2*act[0]+act[1],j[idx("Learned")])
            assert (j[idx("Cap")]!=3).all()
            for k in range(4):
                assert (j[idx(str(k))]==k).all()
            assert np.array_equal(j[idx("Static")],data["value"][:,1:5].argmin(1))
            assert np.array_equal(j[idx("Open")]//2,j[idx("Learned")]//2)
            chosen=j[idx("Learned")]
            if name==A.PRIMARY:
                for q in A.SAME_PLAN:
                    assert np.array_equal(j[A.columns(name).index(q)],chosen)
            v=data["pred"][idx("0")+chosen.astype(int),np.arange(n)]
            w=data["pred"][idx("Learned")]
            np.testing.assert_allclose(v,w,atol=2.e-6,rtol=2.e-5)
    return True


def store(stem,name,meta,values,n=A.RECORDS):
    validate(values,name,n)
    stem.parent.mkdir(exist_ok=True,parents=True)
    temp=stem.with_suffix(".part")
    with temp.open("wb")as f:np.savez(f,**values)
    path=stem.with_suffix(".npz")
    os.replace(temp,path)
    info=dict(meta,file=checksum(path),size=path.stat().st_size,records=n,name=name)
    put(stem.with_suffix(".json"),encode(info))
    return info


def recover(stem,name,expected=None,n=A.RECORDS):
    path=stem.with_suffix(".npz")
    info=read(stem.with_suffix(".json"))
    if expected is not None:assert info==expected
    assert info["name"]==name and info["records"]==n and info["size"]==path.stat().st_size
    assert digest(info["file"])==checksum(path)
    with np.load(path,allow_pickle=False)as z:
        data={k:z[k] for k in z}
    validate(data,name,n)
    return data,info


def inventory():
    for slot in range(8):
        for k in A.MODELS:
            for c in A.CLOCKS:yield slot,k,c
    for k in A.STATIC[3:]:yield -1,k,"static"


def identifier(i,k,c):return str(i)+"_"+k+"_"+c
