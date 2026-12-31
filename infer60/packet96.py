"""Only precommitted instrumentation is accessible via this interface.

The reader receives tensors h, q and a gap. There is no sensor search.
The dataset identifier, addresses, output grouping and clocks belong to
the enclosing scheduler. The algorithms operate on one history at a time.
"""
from pathlib import Path
import hashlib,sys
import numpy as np,torch
from .registry import ar,save

PUBLIC="feb4f8a9c1e11f9ba49f20aa9bf3fade843712caeca146f29d1b5b2a2b3fbeca"
PAIRS="82dfca272de1952993e8c74d72c1c8e3bfc6c5ac6ee64e70785759ead3ffc161"
ROOTS=dict(public="release80a",pairs="reserve92a")
KEYS=dict(public=PUBLIC,pairs=PAIRS)
CLOCKS=("fixed","time","early")
GAPS=(14,4)
LABELS=("Air","Caps","Cooling","Dry","Jets","Phase")
PAIRED=("Advect","Disperse","Attenuate","Exchange")
SCENARIO=("Reverse","TwinState","Unseen")
PICK="actions96a"
SELECTION="decision.json"
MODELS={80:"d49c0d58cf48fb2890b0ad56648a914c20ce93bda1587880751da2c60517322d",81:"6c3a508f450f07ee001a6a52490e851af5c018dd7511e36db51215eaa0acde38",
        83:"f11925d7a706557b4559e075ce9aa574f4273bac59b89fb4f43f34faf58740ca"}


def inventory(home,group):
    f=home/ROOTS[group]/"inventory.json"
    assert ar.stamp(f)==KEYS[group]
    return ar.get(f)


def studies(home,group):
    d=inventory(home,group)
    if group=="public":
        assert tuple(sorted(d))==LABELS
        for g in GAPS:
            for p in LABELS:
                n,t,sha=d[p]["n"],d[p]["t"],d[p]["instrument"][str(g)]
                yield p+str(g),g,n,t,sha
    elif group=="pairs":
        assert len(d)==24
        for g in GAPS:
            for m in PAIRED:
                for test in SCENARIO:
                    k=f"{m}_{test}_{g}"
                    assert d[k]["n"]==256 and d[k]["t"]==1
                    yield k,g,256,1,d[k]["instrument"]
    else:raise KeyError(group)


def plans(home):
    for group in ("public","pairs"):
        for tag,g,n,t,sha in studies(home,group):
            yield group,tag,g,n,t,sha


def lock(home):
    result={}
    for group,tag,g,n,t,sha in plans(home):
        # Dense is the registered decision before outcomes. No access
        # to instruments is necessary to commit a uniform action.
        action=np.zeros((n,t),dtype="u1")
        f=home/PICK/(tag+".npz")
        if f.exists():
            k=ar.stamp(f)
            record=ar.load(f,k)
            assert set(record)=={"choice"}and np.array_equal(record["choice"],action)
            assert record["choice"].dtype==action.dtype
        else:k=save(f,choice=action)
        assert tag not in result
        result[tag]=dict(action=k,group=group,gap=g,n=n,t=t,instrument=sha)
    assert len(result)==36
    for group,count in (("pairs",3072),("public",7785)):
        for g in GAPS:
            assert sum(v["n"]*v["t"]for v in result.values()
                       if v["group"]==group and v["gap"]==g)==count
    f=home/PICK/SELECTION
    data=dict(decisions=result,inventories=KEYS,price=75,history=4060,layout="Dense")
    if not f.exists():ar.put(f,data)
    assert ar.get(f)==data
    print("locked",ar.stamp(f),flush=True)


def read(home,key,row,device):
    group,tag,g,n,t,sha=row
    f=home/PICK/SELECTION
    assert ar.stamp(f)==key
    d=ar.get(f)
    a=d['decisions'][tag]
    assert d["inventories"]==KEYS
    assert (a["group"],a["gap"],a["instrument"],a["n"],a["t"])==(group,g,sha,n,t)
    pick=ar.load(home/PICK/(tag+".npz"),a["action"])["choice"]
    assert pick.shape==(n,t) and (pick==0).all() and pick.dtype==np.uint8
    obs=ar.load(home/ROOTS[group]/"instrument"/(tag+".npz"),sha)
    assert set(obs)=={"h","q"} and obs["h"].dtype==obs["q"].dtype==np.float32
    assert obs["h"].shape==(n,4060) and obs["q"].shape==(n,t,75)
    assert all(np.isfinite(x).all()for x in obs.values())
    return tuple(torch.as_tensor(obs[z],device=device)for z in ("h","q"))


def path(root,group,tag,role,i=None,clock=None):
    label="_".join(str(u)for u in (tag,role,i,clock)if u is not None)
    return root/group/role/(label+".npz")


def done(f,key,sha):
    src=f.with_suffix(".json")
    if not src.is_file():return False
    rec=ar.get(src)
    assert rec["choice"]==key and rec["input"]==sha and rec["digest"]==ar.stamp(f)
    return True


def write(f,key,sha,items,**info):
    f.parent.mkdir(parents=True,exist_ok=True)
    vals={k:a.detach().cpu().numpy()if torch.is_tensor(a)else a for k,a in items.items()}
    if "pred"in vals:
        p=vals["pred"]
        assert p.ndim==4 and p.shape[-1]==16 and p.dtype==np.float64
        assert p.shape[2]==len(info["names"])==len(set(info["names"]))
    k=save(f,**vals)
    ar.put(f.with_suffix(".json"),dict(digest=k,choice=key,input=sha,**info))
    return k


def load(f,key,sha):
    d=ar.get(f.with_suffix(".json"))
    assert d["choice"]==key and d["input"]==sha
    return d,ar.load(f,d["digest"])


if __name__=="__main__":
    task,home=sys.argv[1:]
    assert task=="lock"
    (Path(home)/PICK).mkdir(exist_ok=True)
    lock(Path(home))
