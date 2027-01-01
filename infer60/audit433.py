"""Assess redundant images on the official Vessel development partition on GPFS."""
from pathlib import Path
import sys,hashlib,torch,numpy as np
from .registry import ar,table,save
from .report69 import archive
from . import full430 as v
ROOT="audit433a"
LOCK="35302623fd7ba91bd34ef3c64f1c625b38ce894c689e685fdaaf44ee558018fb"
def get(home,tag):
    f=home/v.ROOT/"sealed.json"
    assert ar.stamp(f)==LOCK
    p=f.parent/(tag+".npz")
    assert ar.stamp(p)==ar.get(f)["files"][tag]["sha"]
    with np.load(p,allow_pickle=False)as z:return {k:z[k]for k in z.files}
def d4(x):
    for f in (x,x[...,::-1]):
        for k in range(4):yield np.rot90(f,k,axes=(-2,-1))
def codes(x):
    return [hashlib.sha256(u.tobytes()).digest()for u in x]
def groups(x):
    orientations=[codes(t)for t in d4(x)]
    return orientations[0],[min(a)for a in zip(*orientations)]
def pool(x):
    return x.reshape(len(x),32,4,32,4).mean((2,4))
def unit(x):
    a=np.ascontiguousarray(x.reshape(len(x),-1),dtype=np.float32)
    a=a-a.mean(1,keepdims=True)
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-6)
def compare(test,train):
    # D4 full-image matches, average pool NCC, and exact nonconstant 32x32 tiles.
    # Cropping at arbitrary offsets and continuous rotations can remain undetected.
    u,ut=groups(train)
    v,vt=groups(test)
    r=set(u);s=set(ut)
    def patches(img):
        return img.reshape(len(img),4,32,4,32).swapaxes(2,3).reshape(-1,32,32)
    def keys(x):
        t=patches(x)
        ok=t.std((1,2))>.1
        return np.array([hashlib.blake2b(g.tobytes(),digest_size=16).digest()if h else b"" for g,h in zip(t,ok)],dtype="S16").reshape(-1,16)
    index=set(keys(train).flatten())-{b""}
    tile=np.array([sum(z in index for z in a)for a in keys(test)])
    tr=unit(pool(train))
    q=pool(test)
    match=np.full((len(q),len(tr)), -2.,np.float32)
    for t in d4(q):np.maximum(match,unit(t)@tr.T,out=match)
    internal=np.full((len(q),len(q)),-2.,np.float32)
    for t in d4(q):np.maximum(internal,unit(t)@unit(q).T,out=internal)
    prev=np.tril(internal,k=-1).max(1)
    direct=np.asarray([a in r for a in v])
    equal=np.asarray([a in s for a in vt])
    near=match.max(1)
    repeat=np.asarray([a in vt[:i]for i,a in enumerate(vt)])
    clean=~(equal|(near>=.97)|(tile>=4)|repeat|(prev>=.97))
    props=dict(n=len(q),direct=int(direct.sum()),dihedral=int(equal.sum()),near97=int((near>=.97).sum()),
               near90=int((near>=.90).sum()),tiles4=int((tile>=4).sum()),repeat=int(repeat.sum()),
               eligible=int(clean.sum()),median=float(np.median(near)),train_unique=len(r),train_d4=len(s))
    return props,dict(clean=clean,direct=direct,equal=equal,near=near,tiles=tile,internal=internal,matching=match.argmax(1))
def run(home):
    root=home/ROOT
    root.mkdir(exist_ok=True)
    train=get(home,"train")
    val=get(home,"val")
    print("fields",np.unique(train["image"][:10])[:12],np.quantile(train["image"].std((1,2)),[0,.02,.5,1]),flush=True)
    props,scores=compare(val["image"],train["image"])
    print("validation",props,flush=True)
    for name,rec in (("train",train),("val",val)):
        t=rec if name=="train"else {k:r[scores["clean"]]for k,r in rec.items()}
        sha=save(root/(name+".npz"),**t)if name=="val"else ar.stamp(home/v.ROOT/"train.npz")
        if name=="train":parts={}
        parts[name]=dict(n=len(t["image"]),sha=sha)
    mh=save(root/"audit.npz",**scores)
    ar.put(root/"sealed.json",dict(source=LOCK,files=parts,matches=mh,validation=props))
    print("end",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json"],"pack433_")
if __name__=="__main__":run(Path(sys.argv[1]))
