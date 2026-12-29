"""Curator phase. Never import a learned model here."""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from . import archive as ar
from .aperture import GAPS,N,COMMON,PRICE,contract,start
from .horizon_data import PANELS,COUNTS,UNITS,WINDOWS,SAMPLES,inventory,work
from .overlap import prior_hashes


def identity(meta,distinct=False):
    if "url" in meta:
        # Drop the revision in case two manifests reference the same file by different commits.
        k=meta.get("row",meta.get("episode"))
        if k is not None:
            base=meta["url"].rsplit("/",1)[-1]
            if distinct:
                for sub in ("train","valid","test"):
                    if "/data/"+sub+"/"in meta["url"]:base=sub+"/"+base
            return ("file",base,int(k))
    if "seed" in meta:return ("seed",int(meta["seed"]))


def history(previous,distinct=False):
    smoke,pressure=prior_hashes(previous)
    seen=smoke|pressure
    items=set()
    blocks=set()
    sources={}
    for f in sorted((previous/"h53").glob("*/panels/*Sources.json")):
        rows=ar.get(f)
        sources[f.parent.parent.name+"/"+f.name]=dict(sha=ar.stamp(f),records=len(rows))
        for q in rows:
            a=q.get("proof",q)
            if "initial" in a:seen.add(a["initial"])
            if identity(a,distinct) is not None:items.add(identity(a,distinct))
            for k in ("block","frames","digest"):
                if isinstance(a.get(k),str):blocks.add(a[k])
    assert len(sources)>=30 and len(seen)>4000
    return seen,items,blocks,sources


def separate(x,dt):
    t=contract()
    assert x.ndim==2 and x.shape[1]==len(t["union"]) and len(dt)==len(x)
    assert np.isfinite(x).all()and np.isfinite(dt).all()and dt.min()>0
    obs=np.stack([np.column_stack([start(x,g),np.full(len(x),j),dt])for j,g in enumerate(GAPS)]).astype("f")
    rest=np.stack([x[:,ix[:,COMMON:]]for ix in t["index"]])
    assert obs.shape==(3,len(x),COMMON+2)and rest.shape==(3,len(x),N,PRICE)
    for j,ix in enumerate(t["index"]):
        assert (ix[:,:COMMON]==ix[:1,:COMMON]).all()
        for k in range(N):
            q=np.concatenate((obs[j,:,:COMMON],rest[j,:,k]),1)
            assert np.array_equal(x[:,ix[k]],q) and len(np.unique(ix[k]))==COMMON+PRICE
    return obs,rest


def check(root,p,i,mapping,samples=SAMPLES,start=(13579111,1867)):
    r=ar.get(root/"proof"/f"{p}{i}.json")
    assert r["panel"]==p and r["index"]==i
    d=r["info"]
    if p=="Rolls":
        ra,pr,_=samples[i]
        assert (d["case"],d["ra"],d["pr"],d["seed"],r["unit"])==(i,ra,pr,start[0]+start[1]*i,i//2)
        assert d["size"]==96 and d["peak_cfl"]<1 and d["max_boundary"]<1.e-9
    else:
        f,j,k=mapping[p,i]
        first=f.first
        if p=="Elastic":
            from .horizon_data import continuous_time
            first=continuous_time(ar.get(root/"headers"/(f.tag+".json"))["clock"][j])
        assert (d["url"],d["row"],d["first"],r["unit"])==(f.url,j,first,k)
        assert d["head"]==ar.stamp(root/"headers"/(f.tag+".json"))
        begin=f.offset+f.frame*f.nt*j
        runs=d["ranges"]
        assert runs[0]==[begin,f.frame,d["initial"]]
        off=begin+first*f.frame
        for a,n,digest in runs[1:]:
            assert a==off and n>0 and not n%f.frame and len(digest)==64
            off+=n
        assert off==begin+(first+7)*f.frame
    t=ar.load(root/"records"/f"{p}{i}.npz",r["record"])
    n=r["n"]
    assert t["y"].shape==(n,16)and all(np.isfinite(v).all()and len(v)==n for v in t.values())
    for name,val in (("unit",r["unit"]),("row",d.get("row",i)),("record",i)):
        t[name]=np.full(n,val,dtype="i2")
    return r,t


def split(root,previous,pilot,options,answers,audit,
          survey=(PANELS,COUNTS,UNITS,WINDOWS,SAMPLES,inventory,work),
          past=None,start=(13579111,1867),audit_extension=None):
    panels,counts,groups,totals,samples,files,assign=survey
    seen,items,blocks,sources=history(previous,past is not None)
    if past is not None:
        old=ar.get(past/"manifest.json")
        for p,m in old["panels"].items():
            f=past/(p+"Sources.json")
            assert ar.stamp(f)==m["provenance"]
            s=ar.get(f)
            assert len(s)==m["records"]
            for z in s:
                old_row=z["info"]
                seen.add(old_row["initial"])
                items.add(identity(old_row,True))
                blocks.add(old_row["block"])
            sources["aperture/"+p]=dict(sha=ar.stamp(f),records=len(s))
    if audit_extension is not None:audit_extension(seen,items,blocks,sources)
    mapping={(f.panel,i):(f,j,k)for f in files()for i,j,k in assign(f)}
    keys=("initial","id","block")
    allkeys={k:[]for k in keys}
    record={}
    pilot_only={}
    hashes=dict(initial=len(seen),id=len(items),block=len(blocks))
    for p,n,units,windows in zip(panels,counts,groups,totals):
        rows,data=zip(*(check(root,p,i,mapping,samples,start)for i in range(n)))
        x={k:np.concatenate([q[k]for q in data])for k in data[0]}
        assert len(x["y"])==windows and np.array_equal(np.unique(x["unit"]),np.arange(units))
        d=[r["info"]for r in rows]
        duplicate={}
        for k,prior in zip(keys,(seen,items,blocks)):
            z=[identity(a,past is not None)if k=="id"else a[k]for a in d]
            assert None not in z
            duplicate[k]=dict(distinct=len(set(z)),prior=sum(a in prior for a in z),max=max(Counter(z).values()))
            allkeys[k].extend(z)
        obs,rest=separate(x.pop("pool"),x["dt"])
        file=p+".npz"
        v=ar.pack(pilot/file,x=obs)
        w=ar.pack(options/file,x=rest)
        b=ar.pack(answers/file,**x)
        ar.put(audit/(p+"Sources.json"),rows)
        pilot_only[p]=v
        record[p]=dict(pilot=v,extra=w,answer=b,records=n,units=units,windows=windows,
                       clock_error=float(x["clock_error"].max()),duplicates=duplicate,
                       provenance=ar.stamp(audit/(p+"Sources.json")))
        print(p,n,windows,duplicate,flush=True)
    collision={k:len(a)-len(set(a))for k,a in allkeys.items()}
    eligible=not any(collision.values())and not any(q["prior"] for r in record.values()for q in r["duplicates"].values())
    mesh={str(i):ar.get(root/f"refine{i}.json")for i in (2,42)}
    sizes={k:max(r[2]/max(r[3],1.e-20)for r in q["check"]["increments"])for k,q in mesh.items()}
    if past is not None:eligible=eligible and max(sizes.values())<.05
    ar.put(audit/"mesh.json",mesh)
    ar.put(pilot/"pilot.json",pilot_only)
    ar.put(audit/"manifest.json",dict(panels=record,eligible=eligible,prior=hashes,sources=sources,
           mesh=sizes,mesh_hash=ar.stamp(audit/"mesh.json"),collisions=collision,pilot=ar.stamp(pilot/"pilot.json")))
    print("split",ar.stamp(audit/"manifest.json"),eligible,hashes,collision,sizes,flush=True)


if __name__=="__main__":split(*map(Path,sys.argv[1:]))
