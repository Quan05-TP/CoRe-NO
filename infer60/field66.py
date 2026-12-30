"""Acquire just the reserved three H66 datasets, with no target-specific model inputs."""
import sys,io,os,time,datetime,hashlib,base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import h5py
import numpy as np
import requests
from reach53.aperture import CORE,design
from reach53 import archive as ar
from .deposit65 import fetch
from .ledger65 import REGISTER

SIM="Drop"
ATM="Air"
SST="Ocean"
DATA=(SIM,ATM,SST)
GAPS=(14,4)
ROOT="field66a"
SPLIT="split66a"
TICKS=tuple(datetime.date(y,m,15)for y in range(2017,2023)for m in range(1,13))
REPO="ComplexMultiphaseFlows/SIDA"
REV="dad8d227c3fdfc35947b51b2a3e6fdeb09a5ccbb"
SIM_BYTES=3070327168
SIM_HASH="a886f2fecf9e55c58a9b21cbaa5ce30ed0c4921a5e1b363c97f71e6895f3287a"
ZARR="https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr/"
NOAA=("https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com/data/v2.1/avhrr/",
      "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/")
LENGTHS={SIM:32,ATM:72,SST:72}
UNITS={SIM:32,ATM:24,SST:24}
SPACE={SIM:((24,48,72,96),(32,80,128,176,224)),ATM:((120,240,360,480,600),range(72,1369,144))}
SPACE[SST]=SPACE[ATM]


def web(urls,limit=9_000_000):
    for j in range(9):
        url=urls[j%len(urls)]
        try:
            with requests.get(url,headers={"Accept-Encoding":"identity"},timeout=(10,60),stream=True)as r:
                assert r.url.startswith("https://")
                r.raise_for_status()
                assert r.status_code==200
                body=r.raw.read(limit+1)
                assert 0<len(body)<=limit
                if "Content-Length"in r.headers:assert len(body)==int(r.headers["Content-Length"])
                if "x-goog-hash"in r.headers:
                    for value in r.headers["x-goog-hash"].split(","):
                        if value.strip().startswith("md5="):
                            assert hashlib.md5(body).digest()==base64.b64decode(value.strip().split("=",1)[1])
                return body
        except (AssertionError,OSError,requests.RequestException)as e:
            if j==8:raise RuntimeError((url.rsplit("/",1)[-1],type(e).__name__))from None
            time.sleep(j+1)


def pull(root,key,urls):
    f=root/"source"/key
    meta=f.with_suffix(f.suffix+".json")
    if not meta.is_file():
        body=web(urls)
        # The two Zarr descriptors and a time chunk are shared by all
        # eight workers. Serialize publication, then verify byte agreement.
        import fcntl
        f.parent.mkdir(exist_ok=True,parents=True)
        with f.with_name(f.name+".lock").open("a")as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            ar.write(f,body)
            ar.put(meta,dict(name=key,sha=ar.sha(body)))
    doc=ar.get(meta)
    assert doc["name"]==key and ar.stamp(f)==doc["sha"]
    return f.read_bytes(),doc["sha"]


def start(home,slot):
    root=home/ROOT
    f=root/"source"/"test.h5"
    if not f.is_file():
        d=fetch("/api/datasets/"+REPO+"/revision/"+REV+"?blobs=true")
        source=next(s for s in d["siblings"]if s["rfilename"]=="test.h5")
        assert d["sha"]==REV and source["size"]==SIM_BYTES and source["lfs"]["sha256"]==SIM_HASH
        url="/datasets/"+REPO+"/resolve/"+REV+"/test.h5"
        chunk=8_000_000
        spans=[(j,min(SIM_BYTES-j,chunk))for j in range(0,SIM_BYTES,chunk)]
        def sub(item):
            pos,n=item
            dst=root/"parts"/str(pos)
            if not dst.is_file():
                ar.write(dst,fetch(url,SIM_BYTES,item))
            assert dst.stat().st_size==n
            return pos
        jobs=spans[slot::8]
        with ThreadPoolExecutor(2)as pool:
            for j,k in enumerate(pool.map(sub,jobs)):
                if j%10==0:print("download",slot,j+1,len(jobs),flush=True)
        ar.put(root/"parts"/("host%d.json"%slot),dict(index=slot,spans=jobs))
    print("ranges",slot,flush=True)


def merge(home):
    root=home/ROOT
    f=root/"source"/"test.h5"
    if not f.is_file():
        for j in range(8):assert ar.get(root/"parts"/("host%d.json"%j))["index"]==j
        tmp=f.with_suffix(".partial"+str(os.getpid()))
        f.parent.mkdir(exist_ok=True,parents=True)
        with tmp.open("xb")as out:
            for j in range(0,SIM_BYTES,8_000_000):
                out.write((root/"parts"/str(j)).read_bytes())
        assert tmp.stat().st_size==SIM_BYTES and ar.stamp(tmp)==SIM_HASH
        os.link(tmp,f)
        tmp.unlink()
    assert ar.stamp(f)==SIM_HASH
    with h5py.File(f,"r")as h:
        assert len(h)==LENGTHS[SIM]
        for k in sorted(h):
            z=h[k]["Pressure"]
            assert z.shape==(61,1,128,256)and z.dtype==np.dtype("float64")
    ar.put(root/"source"/"drop.json",dict(sha=SIM_HASH))
    print("file",SIM_HASH,flush=True)


def sea(root,date):
    key=date.strftime("%Y%m%d")
    part=key[:6]+"/oisst-avhrr-v02r01."+key+".nc"
    b,sha=pull(root,"sst"+key+".nc",[x+part for x in NOAA])
    with h5py.File(io.BytesIO(b),"r")as h:
        z=h["sst"]
        assert z.shape==(1,1,720,1440)
        assert h["time"].attrs["units"].decode().startswith("days since 1978-01-01")
        assert abs(float(h["time"][0])-(date-datetime.date(1978,1,1)).days)<.6
        a=z[0,0]
        missing=a==np.asarray(z.attrs["_FillValue"]).item()
        x=a.astype("d")*np.asarray(z.attrs["scale_factor"]).item()+np.asarray(z.attrs.get("add_offset",0.)).item()
        x[missing]=np.nan
        assert ((x[np.isfinite(x)]>=-10)&(x[np.isfinite(x)]<60)).all()
        return x.astype("f"),sha


def field(root,day):
    import numcodecs
    assert numcodecs.__version__=="0.11.0"
    import json
    pressure="mean_sea_level_pressure"
    D=(day-datetime.date(1959,1,1)).days*4
    j,at=divmod(D,23386)
    def decode(name,logical):
        doc,meta=pull(root,name+".meta",[ZARR+name+"/.zarray"])
        prop=json.loads(doc)
        assert prop["zarr_format"]==2 and prop["order"]=="C" and prop["filters"] is None
        assert prop["compressor"]["id"]=="blosc"
        payload,h=pull(root,name+"_"+logical+".raw",[ZARR+name+"/"+logical])
        decoded=numcodecs.get_codec(prop["compressor"]).decode(payload)
        v=np.frombuffer(decoded,dtype=prop["dtype"]).reshape(prop["chunks"])
        return v,h,meta
    times,ht,mt=decode("time",str(j))
    assert times.shape==(23386,) and np.array_equal(times[at-4:at+1],6*np.arange(D-4,D+1))
    blocks=[]
    marks=[]
    for l in range(D-4,D+1):
        z,h,m=decode(pressure,str(l)+".0.0")
        assert z.dtype==np.dtype("float32") and z.shape==(1,721,1440)
        assert np.isfinite(z).all()
        blocks.append(z[0])
        marks.append(h)
    return np.stack(blocks),dict(chunk=marks,time=ht,metadata=[mt,m])


def block(root,p,i):
    if p==SIM:
        v=ar.get(root/"source"/"drop.json")
        assert v["sha"]==SIM_HASH
        with h5py.File(root/"source"/"test.h5","r")as h:
            name=sorted(h)[i]
            z=h[name]["Pressure"][:,0]
            t=np.array([12,24,36,48,60])
            return z[t[:,None]+np.arange(-4,1)],t,dict(id=name,sha=SIM_HASH)
    d=TICKS[i]
    if p==SST:
        z,h=zip(*(sea(root,d+datetime.timedelta(days=k))for k in range(-4,1)))
        data,attr=np.stack(z),dict(days=h)
    else:
        data,attr=field(root,d)
    return data[None],np.array([int(d.strftime("%Y%m%d"))]),dict(id=d.isoformat(),**attr)


def record(root,p,i):
    f=root/"input"/("%s_%03d.npz"%(p,i))
    meta=f.with_suffix(".json")
    if meta.is_file():
        z=ar.get(meta)
        assert z["panel"]==p and z["index"]==i and ar.stamp(f)==z["sha"]
        return z
    z,ends,origin=block(root,p,i)
    assert z.shape[1]==5
    layout=np.stack([design(g)for g in GAPS])
    loc=np.array(CORE)
    kept=[]
    excluded=[]
    cluster=i if p==SIM else i//3
    for j,step in enumerate(ends):
        for u in SPACE[p][0]:
            for v in SPACE[p][1]:
                x=z[j,layout[...,2]+4,u+layout[...,0],v+layout[...,1]]
                y=z[j][-2:,u+loc[:,0],v+loc[:,1]]
                assert y.shape==(2,16)
                if not (np.isfinite(x).all()and np.isfinite(y).all()):
                    assert p==SST
                    excluded.append([int(step),u,v])
                    continue
                assert x.shape==(2,6,75)and (x[:,:,:27]==x[:,:1,:27]).all()
                kept.append((x.astype("f"),y[1].astype("d")-y[0].astype("d"),cluster,step,u,v))
    assert len(kept)>0
    data=dict(zip(("x","y","cluster","time","first","second"),map(np.stack,zip(*kept))))
    proof=ar.pack(f,**data)
    info=dict(panel=p,index=i,source=origin,sha=proof,digest=ar.sha(z.tobytes()),rows=len(kept),dropped=excluded)
    ar.put(meta,info)
    return info


def acquire(home,slot):
    root=home/ROOT
    def queue(p):
        for i in range(slot,LENGTHS[p],8):
            q=record(root,p,i)
            print("ready",slot,p,i,q["rows"],len(q["dropped"]),flush=True)
    with ThreadPoolExecutor(3)as pool:
        tasks=[pool.submit(queue,p)for p in (ATM,SST)]
        tasks.append(pool.submit(start,home,slot))
        for t in tasks:t.result()
    print("loaded",slot,flush=True)


def seal(home):
    root=home/ROOT
    merge(home)
    earlier=home/"split65a"/"manifest.json"
    assert ar.stamp(earlier)==REGISTER
    seen={k for z in ar.get(earlier)["panels"].values()for k in z["digests"]}
    rows={}
    for p in DATA:
        allq=[record(root,p,j)for j in range(LENGTHS[p])]
        assert len({rec["source"]["id"]for rec in allq})==len(allq)
        segments=[]
        for i,q in enumerate(allq):
            assert q["digest"] not in seen
            seen.add(q["digest"])
            v=ar.load(root/"input"/("%s_%03d.npz"%(p,i)),q["sha"])
            assert len(v["y"])==q["rows"]
            assert np.all(v["cluster"]==(i if p==SIM else i//3))
            segments.append(v)
        out={k:np.concatenate([w[k]for w in segments])for k in segments[0]}
        x=out.pop("x")
        size=len(x)
        excluded=sum(len(z["dropped"])for z in allq)
        assert size+excluded==(3200 if p==SIM else 3600)
        assert excluded==0 or p==SST
        assert x.shape==(size,2,6,75) and out["y"].shape==(size,16)
        assert np.all(x[:,:,:,0:27]==x[:,:,:1,0:27])and x.dtype==np.float32
        pilot=ar.pack(home/"pilot66a"/(p+".npz"),v=x[:,:,0,:27])
        extra=ar.pack(home/"extra66a"/(p+".npz"),v=x[:,:,:,27:])
        answer=ar.pack(home/"answer66a"/(p+".npz"),**out)
        count=np.bincount(out["cluster"],minlength=UNITS[p])
        assert count.shape==(UNITS[p],)and (count>0).all()
        tracker=home/SPLIT/(p+".json")
        ar.put(tracker,allq)
        rows[p]=dict(origin=ar.stamp(tracker),members=count.tolist(),pilot=pilot,
             extra=extra,answer=answer,count=size,excluded=excluded)
        print("panel",p,size,len(count),excluded,flush=True)
    f=home/SPLIT/"manifest.json"
    ar.put(f,dict(panels=rows,gaps=GAPS,previous=REGISTER))
    print("sealed",ar.stamp(f),flush=True)


if __name__=="__main__":
    job,slot,base=sys.argv[1:]
    home=Path(base)
    if job=="seal":seal(home)
    else:
        assert job==ROOT and 0<=int(slot)<8
        acquire(home,int(slot))
        print("end",slot,flush=True)
