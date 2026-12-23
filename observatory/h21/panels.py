"""Curator-only response alignment. Refuse to read any response before a pinned seal."""
from pathlib import Path
import json
import numpy as np
from . import lock,exterior as E,damped,paired
from ..h20 import panel as old

NAMES=("Wave-Layer","Wave-Gauss","Forced","Volume","Damped")
SHAPE=((60,1),(60,1),(24,5),(24,8),(120,10))
EXTRA=("rb12","rb20","Difference")
MASS=np.asarray([1/6,1/6,1/4,1/4,1/6])
CENTER=400+np.arange(100).reshape(10,10)[3:7,3:7].ravel()
def aligned(fields):
    f=np.asarray(fields)
    if f.shape[-3:]!=(6,10,10):raise ValueError("six increments")
    f=f.reshape(-1,6,10,10)
    if not np.isfinite(f).all():raise ValueError("nonfinite")
    return f[:,[0,2,3,4,5]].reshape(len(f),500)

def file(root,key,idx,pin):
    dest=root/key/"reference"/(str(idx)+".npz")
    if E.digest(dest)!=pin:raise ValueError("response digest")
    with np.load(dest)as d:
        return aligned(d["delta"])

def ledger(root,k,pin):
    path=root/k/"cohort.json"
    if E.digest(path)!=pin:raise ValueError("cohort")
    return json.loads(path.read_bytes())["entries"]

def align_order(rows):
    names=(*NAMES,*EXTRA[:2])
    idx={}
    p=np.argsort(E.permutation())
    cursor=0
    for n,perm,roster in zip(E.N,(old.order(),damped.order(),paired.order()),rows):
        if n!=len(roster)or len(perm)!=n:raise ValueError("cohort count")
        q=p[cursor:cursor+n][np.argsort(perm)]
        for a,(k,j) in zip(q,roster):
            idx.setdefault(k,{}).setdefault(j,[]).append(a)
        cursor+=n
    result={}
    for k,(g,m) in zip(names,SHAPE+((1,33),(1,33))):
        group=np.array([idx[k][j]for j in sorted(idx[k])])
        if group.shape!=(g,m):raise ValueError((k,group.shape))
        result[k]=group
    if not np.array_equal(np.sort(np.concatenate([z.ravel()for z in result.values()])),np.arange(sum(E.N))):
        raise ValueError("row alignment")
    return result

def load(root,pin,src,ext,blind):
    proof=lock.verify(root,pin)
    if proof["inputs"]!=list(E.BLIND):raise ValueError("cohorts")
    X=E.release(blind)
    pins=[json.loads((path/"blind.json").read_bytes())["cohort"]for path in blind]
    a=old.source(src)
    b=ledger(ext,"Damped",pins[1])
    c=ledger(ext,"Paired",pins[2])
    if pins[0]!=old.COHORT:raise ValueError("older cohort")
    chunks=[]
    ids=[]
    for q in a:
        k,j,n=q["key"],q["index"],q["n"]
        v=file(src,k,j,q["proof"]["response"])
        if len(v)!=n:raise ValueError("unit size")
        chunks.append(v)
        ids.extend([(k,j)]*n)
    if [(q["key"],q["frame"])for q in c]!=[(k,j)for k in paired.CASES for j in paired.CUTS]:
        raise ValueError("paired window order")
    if len(set(q["initial"]for q in c))!=1 or len(set(q["initial"]for q in b))!=len(b):
        raise ValueError("starting conditions")
    rows=[ids,[(damped.PANEL,q["cluster"])for q in b],[(q["key"],0)for q in c]]
    groups=align_order(rows)
    tables=[np.concatenate(chunks)[old.order()]]
    for key,inventory,perm in (("Damped",b,damped.order()),("Paired",c,paired.order())):
        if [q["index"]for q in inventory]!=list(range(len(perm))):raise ValueError(key)
        data=[file(ext,key,q["index"],q["response"])for q in inventory]
        if any(len(z)!=1 for z in data):raise ValueError("window size")
        tables.append(np.vstack(data)[perm])
    Y=np.concatenate(tables)[E.permutation()]
    return X,Y,groups
