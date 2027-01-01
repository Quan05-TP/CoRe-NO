"""Data steward for the WaveBench inverse task. Test labels leave here only for final scoring."""
from pathlib import Path
import sys,hashlib,time,os
import numpy as np
import torch
from torch.nn import functional as F
from .registry import ar,save,table
from .fetch346 import STAGE,FILES,info
from .report69 import archive
RAW=ar.stamp(Path(STAGE)/"sealed.json") if (Path(STAGE)/"sealed.json").is_file()else None
SPLIT="waves347a"

def partition(m):
    if m>=3:return {"digit":np.arange(50)}
    p=torch.randperm(10000,generator=torch.Generator().manual_seed(42)).numpy()
    return dict(train=p[:9000],dev=p[9000:9500],test=p[9500:])

def arrays(home,m):
    f=home/STAGE/"sealed.json"
    assert ar.stamp(f)==RAW
    record=ar.get(f)["files"][m]
    p=f.parent/(FILES[m]+".beton")
    assert p.is_file()and ar.stamp(p)==record["sha"]
    ptr=info(p,record["n"])
    assert ar.sha(ptr.tobytes())==record["pointers"]and not(ptr%4).any()
    raw=np.memmap(p,mode="r",dtype="<f4")
    def field(q):return np.stack([raw[a:a+16384].reshape(128,128)for a in (ptr[:,q]//4).tolist()])
    return field(0),field(1)

def hashes(a):
    return np.stack([np.frombuffer(hashlib.sha256(np.ascontiguousarray(v)).digest(),dtype=np.uint8)for v in a])

def audit_device(x):
    # Only derived train characteristics and integrity statistics.
    z=torch.tensor(x,device="cuda")
    assert torch.isfinite(z).all()
    return dict(vmin=z.min().item(),vmax=z.max().item(),nonzero=(z!=0).float().mean().item(),
                rms=z.square().mean().sqrt().item(),zero=(z.flatten(1).norm(dim=1)==0).sum().item())

def write_record(root,home,i):
    x,y=arrays(home,i)
    parts=partition(i)
    manifest={}
    for s,idx in parts.items():
        for what,v in zip("xy",(x,y)):
            key=f"{what}{i}_{s}"
            a=v[idx]
            assert np.isfinite(a).all()
            label=key if what=="x"or s in ("train","dev")else "vault_"+key
            sha=save(root/(label+".npz"),data=a)
            sha_sig=save(root/("sig_"+key+".npz"),idx=idx,sha=hashes(a))
            row=dict(field=what,kind=s,medium=i%3,group=i,n=len(a),sha=sha,
                     signature=sha_sig,name=label,order=ar.sha(idx.tobytes()))
            manifest[key]=row
            if s=="train":row["characteristics"]=audit_device(a)
    ar.put(root/f"part{i}.json",manifest)

def sig(root,key,lock):
    p=root/("sig_"+key+".npz")
    assert ar.stamp(p)==lock["signature"]
    with np.load(p,allow_pickle=False)as a:
        assert ar.sha(a["idx"].tobytes())==lock["order"]
        return [v.tobytes()for v in a["sha"]]

def names(what):return [f"{what}{i}_{s}"for i in range(6)for s in partition(i)]
def splits(home,m,what):
    x,y=arrays(home,m)
    v=torch.from_numpy(x if what=="x"else y).cuda()
    # Pooled 32x32 proxy for a near-repeat screen. No identities exposed to training.
    out=F.normalize(F.avg_pool2d(v.unsqueeze(1),4,4).flatten(1),dim=1)
    return {f"{what}{m}_{s}":out[ids]for s,ids in partition(m).items()}

def near(root,home,what):
    torch.backends.cuda.matmul.allow_tf32=False
    values={}
    for i in range(6):values.update(splits(home,i,what))
    rows=[]
    for a,u in values.items():
        if a.endswith("train"):continue
        for b,v in values.items():
            if b.split("_")[-1]not in ("train","dev"):continue
            if a==b:continue
            if a.endswith("dev")and b.endswith("dev"):continue
            w=(u@v.T).amax(1)
            rows.append(dict(query=a,reference=b,count=len(u),reference_n=len(v),
                cosine_max=w.max().item(),n_99999=int((w>.99999).sum()),n_999=int((w>.999).sum()),
                n_99=int((w>.99).sum())))
    ar.put(root/f"near_{what}.json",dict(rows=rows))

def summary(root,home):
    manifest={}
    for i in range(6):manifest.update(ar.get(root/f"part{i}.json"))
    exclusion={}
    exact=[]
    near_rows=[]
    for what in "xy":
        ks=names(what)
        h={k:sig(root,k,manifest[k])for k in ks}
        dev={v for k in ks if k.endswith("dev")for v in h[k]}
        test={v for k in ks if k.endswith(("test","digit"))for v in h[k]}
        for key,vals in h.items():
            m=manifest[key]
            s=m["kind"]
            assert len(vals)==m["n"]
            for b,y in h.items():
                z=set(y)
                common=set(vals)&z
                exact.append(dict(query=key,reference=b,n=len(vals),unique=len(set(vals)),
                            shared_unique=len(common),shared_rows=sum(v in z for v in vals),
                            same_index=sum(u==v for u,v in zip(vals,y)) if len(vals)==len(y)else -1))
            if s in ("train","dev"):
                forbid=test if s=="dev"else test|dev
                exclusion.setdefault(key[1:],np.ones(len(vals),bool))
                exclusion[key[1:]]&=np.array([v not in forbid for v in vals])
        near_rows+=ar.get(root/f"near_{what}.json")["rows"]
    for k,keep in exclusion.items():assert keep.sum()>0
    digest=save(root/"masks.npz",**{"m"+k:v for k,v in exclusion.items()})
    table(root/"exact.csv",exact)
    table(root/"near.csv",near_rows)
    table(root/"profiles.csv",[dict(field=d["field"],medium=d["medium"],**d["characteristics"])
                                   for d in manifest.values()if "characteristics"in d])
    files={k:ar.stamp(root/k)for k in ("profiles.csv","near.csv","exact.csv")}
    count={k:int(u.sum())for k,u in exclusion.items()}
    ar.put(root/"split.json",dict(raw=RAW,inputs=manifest,mask=digest,n=count,reports=files))
    print("locked",ar.stamp(root/"split.json"),count)
    print((root/"profiles.csv").read_text())
    print("overlap",[r for r in exact if r["query"].endswith("test")and r["reference"].endswith("train")and r["shared_unique"]])
    print("same order",[(r["query"],r["reference"],r["same_index"])for r in exact if r["query"]=="y0_train"and r["reference"].endswith("train")])
    archive(home,root,[*files,"split.json"],"pack347_")

if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    start=time.perf_counter()
    assert root.name==SPLIT
    if job=="summary":summary(root,home)
    else:
        i=int(job)
        assert 0<=i<8
        if i<6:write_record(root,home,i)
        else:near(root,home,"xy"[i-6])
        print("end",i,round(time.perf_counter()-start,3),flush=True)
