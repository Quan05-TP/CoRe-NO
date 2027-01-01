"""Official FD-DOT target and input redundancy, beyond the published split."""
from pathlib import Path
import sys,hashlib,json,time,numpy as np
from . import data413 as d,judge432 as j,predict431 as p
from .registry import ar,save,table
from .report69 import archive
ROOT="groups454a"
def codes(a):
    return [hashlib.sha256(x.tobytes()).digest()for x in a]
def runs(home):
    root=home/ROOT
    root.mkdir(exist_ok=True)
    src=home/d.DATA/"sealed.json"
    assert ar.stamp(src)==d.LOCK
    t=home/j.ROOT/"source.json"
    info=ar.get(t)
    original=home/p.ROOT/"sealed.json"
    assert ar.stamp(original)==info["predictions"]
    fields=ar.get(src)["data"]
    def load(tag,k):
        if tag=="test":
            r=info["target"] if k=="Y"else ar.get(original)["inputs"]["data"][k]
            f=(t.parent if k=="Y"else original.parent)/r["file"]
        else:
            r=fields[tag+"/"+k];f=src.parent/r["file"]
        assert ar.stamp(f)==r["sha"]
        return np.load(f,mmap_mode="r",allow_pickle=False)
    sets={};inputs={};geoms={};groups={};stats={}
    for tag in ("train","val","test"):
        maps=load(tag,"Y")
        sets[tag]=codes(maps)
        xp=load(tag,"X");pp=load(tag,"P")
        inputs[tag]=[hashlib.sha256(x.tobytes()+q.tobytes()).digest()for x,q in zip(xp,pp)]
        geoms[tag]=[]
        homogeneous=0
        for z in maps:
            # Relative-to-boundary support, for geometry checks only.
            bg=np.median(z.reshape(-1,2),axis=0)
            q=np.abs(z-bg).max(-1)>1.e-5
            if not q.any():homogeneous+=1
            geoms[tag].append(hashlib.sha256(q.tobytes()).digest())
        n=len(maps)
        from collections import Counter
        counts=Counter(sets[tag])
        row=dict(n=n,unique=len(counts),geometries=len(set(geoms[tag])),homogeneous=homogeneous,
            unique_inputs=len(set(inputs[tag])),multiplicity_max=max(counts.values()))
        stats[tag]=row
        print(tag,row,flush=True)
    def mask(a,b):
        allowed=set(a)
        return np.asarray([x in allowed for x in b])
    def group(x):
        axis={k:j for j,k in enumerate(sorted(set(x)))}
        return np.array([axis[k]for k in x],dtype=np.int64)
    groups["test"]=group(sets["test"])
    for key,lst in (("volume",sets),("scan",inputs),("geometry",geoms)):
        tr=mask(lst["train"],lst["test"])
        val=mask(lst["val"],lst["test"])
        all_=mask(lst["val"]+lst["test"],lst["train"])
        groups[key+"_train"]=tr;groups[key+"_val"]=val
        groups[key+"_newtrain"]=~all_
        stats[key]=dict(in_train=int(tr.sum()),in_val=int(val.sum()),novel=int((~(tr|val)).sum()),novel_train=int((~all_).sum()))
        print(key,stats[key],flush=True)
    groups["train"]=group(sets["train"])
    groups["shape"]=group(geoms["test"])
    groups["train_shape"]=group(geoms["train"])
    fresh=~(groups["volume_train"]|groups["volume_val"])
    groups["novel"]=fresh
    stats["fresh_unique"]=len(set(groups["test"][fresh]))
    stats["purged_train"]=int(groups["volume_newtrain"].sum())
    sha=save(root/"private.npz",**groups)
    ar.put(root/"sealed.json",dict(source=ar.stamp(t),stats=stats,sha=sha))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json"],"pack454_")
if __name__=="__main__":runs(Path(sys.argv[1]))
