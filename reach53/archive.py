"""Canonical paired archives. Only x and time reach prediction code."""
from pathlib import Path
import numpy as np
import io
import json
import hashlib
import os
import threading
from .catalogue import PITCHES,expected,select,NAMES,CODES,SIZES,SITES


def sha(body):
    return hashlib.sha256(body).hexdigest()


def stamp(path):
    h=hashlib.sha256()
    with open(path,"rb")as f:
        for x in iter(lambda:f.read(2**20),b""):h.update(x)
    return h.hexdigest()


def write(path,raw):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        if sha(raw)!=stamp(path):raise FileExistsError(path)
        return
    tmp=path.with_suffix(".partial_%d_%d"%(os.getpid(),threading.get_ident()))
    with tmp.open("xb")as f:f.write(raw)
    os.link(tmp,path)
    tmp.unlink()


def put(path,item):
    write(path,(json.dumps(item,sort_keys=True,allow_nan=False)+"\n").encode())


def get(path):
    return json.loads(Path(path).read_bytes())


def pack(path,**info):
    stream=io.BytesIO()
    for v in info.values():
        assert not v.dtype.hasobject and np.isfinite(v).all()
    np.savez_compressed(stream,**info)
    raw=stream.getvalue()
    write(path,raw)
    return sha(raw)


def load(path,proof=None):
    if proof is not None and stamp(path)!=proof:
        raise ValueError("archive failed integrity check")
    with np.load(path,allow_pickle=False)as f:
        return dict(f)


def paths(folder,k,j):
    tag=f"{k}{j:05d}"
    return (folder/"features"/(tag+".npz"),folder/"references"/(tag+".npz"),
            folder/"proof"/(tag+".json"))


def saved(folder,name,j):
    x,y,q=paths(folder,name,j)
    if q.is_file():
        record=get(q)
        assert record["features"]==stamp(x)and record["reference"]==stamp(y)
        return record


def save_trajectory(root,name,blocks,unit,job,info):
    x,y,q=paths(root,name,job)
    rows=[]
    for k,(a,t)in enumerate(blocks):
        for pitch in PITCHES[name]:
            rows.append(select(name,a,t,pitch,unit,job*100+k))
    a,b,c,d=(np.concatenate(v)for v in zip(*rows))
    one=pack(x,x=a,t=b)
    two=pack(y,y=c,index=d)
    doc=dict(name=name,job=job,unit=unit,records=len(a),features=one,reference=two,proof=info)
    put(q,doc)
    return doc


def assemble(root,name,count,maxrows=1080):
    logs=[saved(root,name,j)for j in range(count)]
    assert sum(d['records']for d in logs)==expected(name)
    features,references=[],[]
    for d in logs:
        x,y,q=paths(root,name,d['job'])
        a=load(x,d["features"])
        b=load(y,d["reference"])
        assert set(a)=={"x","t"} and set(b)=={"y","index"}
        features.append(a)
        references.append(b)
    def join(key,records):
        return np.concatenate([q[key]for q in records])
    x,t,y,idx=join("x",features),join("t",features),join("y",references),join("index",references)
    assert len(x)==len(t)==len(y)==len(idx)
    assert np.all(idx[:,0]==CODES[name]) and np.array_equal(np.unique(idx[:,1]),np.arange(SIZES[name]))
    assert len(np.unique(idx,axis=0))==len(idx)
    target=root/"panels"
    parts=[]
    for i,start in enumerate(range(0,len(x),maxrows)):
        end=min(len(x),start+maxrows)
        b=target/f"{name}Block{i:02d}.npz"
        parts.append(dict(file=b.name,start=start,end=end,sha=pack(b,x=x[start:end],t=t[start:end])))
    lab=target/f"{name}Answers.npz"
    h=pack(lab,y=y,index=idx)
    public=dict(name=name,parts=parts,records=len(x),coordinates=sha(np.asarray(SITES,"<i4").tobytes()))
    put(target/f"{name}Input.json",public)
    put(target/f"{name}Sources.json",logs)
    put(target/f"{name}Output.json",dict(records=len(y),sha=h,file=lab.name,
                                        source=stamp(target/f"{name}Sources.json")))
    return public


def verify(root,name,demo=False):
    a=get(root/f"{name}Input.json")
    if a["name"]!=name or a["coordinates"]!=sha(np.asarray(SITES,"<i4").tobytes()):
        raise ValueError("geometry mismatch")
    n=a['records']
    assert n==expected(name) or demo
    x=np.empty((n,11,122),dtype='f')
    t=np.empty((n,11),dtype='d')
    i=0
    for b in a["parts"]:
        assert i==b["start"] and b["end"]<=n and Path(b["file"]).name==b["file"]
        d=load(root/b["file"],b["sha"])
        assert set(d)=={"x","t"}
        u=slice(i,b["end"])
        x[u]=d["x"]
        t[u]=d["t"]
        i=b["end"]
    assert i==n and np.isfinite(x).all() and (np.diff(t,axis=1)>0.).all()
    return x,t
