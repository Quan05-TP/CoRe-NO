"""Separate acquisition, response storage and statistical units."""
from pathlib import Path
import json,sys,struct
import numpy as np
from hashlib import sha256
from observatory.h22 import bank as B
from .pressure import OFFSETS, WAVES
from .porous import FOLDER
from .filtered import STRESS
PANELS=(*WAVES,FOLDER,STRESS)
SIZES=(480,480,92,536)
PILOT=16
SEED=42987421


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def doc(f):
    return json.loads(f.read_bytes())


def geometry():
    g=np.asarray(doc(Path(B.__file__).with_name("geometry.json"))["grid"])
    if g.shape!=(124,3)or len(np.unique(g,axis=0))!=124:
        raise ValueError("shared measurements")
    for m in B.MODES:
        v,ids=B.geometry(m)[:2]
        if not np.array_equal(g[ids],v)or not np.array_equal(ids[:16],np.arange(16)):
            raise ValueError("layout")
    i,j,t=g.T
    if np.any((i>=5)&(i<15)&(j>=5)&(j<15))or t.min()<-12 or t.max()>0:
        raise ValueError("mask")
    return i,j,t


def verify_offsets(root,k):
    # Read the on-disk B-tree leaves independently of h5py.
    from observatory.h19 import pdegym as P
    table=P.catalogue(root,k)
    folder=root/k
    leaves={}
    for f in sorted((folder/"index").glob("*.npz")):
        a=P.read(f)
        b=a["b"].tobytes()
        if str(a["url"])!=P.url(k)or int(a["size"])!=P.PDE[k][2]or P.sha(b)!=str(a["sha"]):
            raise ValueError(k)
        if b[:6]!=b"TREE\x01\x00":
            continue
        for h in range(int.from_bytes(b[6:8],"little")):
            n,flag,j,t,x,y,z,address=struct.unpack_from("<II5QQ",b,24+56*h)
            if n!=P.BLOCK or flag or x or y or z:
                raise ValueError("key format")
            leaves[j,t]=address
    offsets=[]
    for j in OFFSETS:
        row=table[str(j)]
        if len(row)!=P.PDE[k][1]:
            raise ValueError("history")
        for t,o in enumerate(row):
            if leaves[j,t]!=o or o+P.BLOCK>P.PDE[k][2]:
                raise ValueError((j,t,o))
            offsets.append(o)
        proof=doc(folder/"proof"/f"{j}.json")
        actual=[list(p[:2])for p in proof["parts"]]
        expected=[[a,len(b)]for a,b in P.runs(row)]
        if actual!=expected or proof["frame"]!=P.PDE[k][1]-3:
            raise ValueError("read receipts")
    if np.diff(np.sort(offsets)).min()<P.BLOCK:
        raise ValueError("overlap")
    return len(offsets)


def order():
    return np.random.default_rng(SEED).permutation(sum(SIZES))


def catalog(root):
    raw=root/"sealed"
    x,y,t=geometry()
    rows=[]
    keys=set()
    token=[]
    for family,n in zip(PANELS,SIZES):
        fold=raw/family
        if family in WAVES:
            verify_offsets(raw,family)
            indices=OFFSETS
        else:
            indices=[0]if family==STRESS else range(n)
        group=[]
        for i in indices:
            file=fold/"proof"/f"{i}.json"
            proof=doc(file)
            token.append([family,i,digest(file),proof["input"],proof["response"]])
            a=fold/"cache"/f"{i}.npz"
            b=fold/"reference"/f"{i}.npz"
            if digest(a)!=proof["input"]or digest(b)!=proof["response"]:
                raise ValueError("data changed")
            with np.load(a,allow_pickle=False)as z:
                if z.files!=["x"]:
                    raise ValueError("extra signals")
                v=z["x"]
            if family in WAVES:
                if proof["global_id"]!=7008+i or proof["initial"]in keys:
                    raise ValueError("index")
                keys.add(proof["initial"])
                if v.shape!=(13,20,20)or np.any(v[:,5:15,5:15]):
                    raise ValueError("nonblind grid")
                v=v[12+t,x,y][None]
            elif v.shape!=(proof["n"],124)or proof["index"]!=i:
                raise ValueError("metadata")
            group.append(v)
        full=np.concatenate(group)
        if full.shape!=(n,124)or full.dtype!=np.float32 or not np.isfinite(full).all():
            raise ValueError("inputs")
        rows.append(full)
    observations=np.concatenate(rows)[order()]
    if len(np.unique(observations,axis=0))!=len(observations):
        raise ValueError("duplicate trace")
    return observations,token


def save(root):
    x,token=catalog(root)
    d=root/"contracts"
    d.mkdir(exist_ok=True)
    f=d/"catalog.json"
    note=dict(items=token,shape=list(x.shape),count=list(SIZES),seed=SEED,
              digest=sha256(x.tobytes()).hexdigest())
    if f.exists()and doc(f)!=note:
        raise ValueError("recollection")
    f.write_bytes((json.dumps(note,indent=1)+"\n").encode())
    for m in B.MODES:
        ids=B.geometry(m)[1]
        r=d/(m+".npy")
        z=np.ascontiguousarray(x[:,ids])
        if r.exists()and not np.array_equal(np.load(r,allow_pickle=False),z):
            raise ValueError("receipt")
        np.save(r,z,allow_pickle=False)
    print("catalog",len(x),len(token),digest(f),flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    if len(sys.argv)>2:
        geometry()
        for k in WAVES:
            print(k,verify_offsets(root/"sealed",k),flush=True)
    else:
        save(root)
