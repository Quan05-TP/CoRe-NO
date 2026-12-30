"""Download the prespecified records directly to shared storage, with hashes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,time,os
import requests
from .registry import ar
from . import well69 as well

REPO={"Arena":("pdearena/ShallowWater-2D","c4557b2eae797dd8c339200ce03aeefe3c397176"),
      "Elastic":("polymathic-ai/viscoelastic_instability","cf278827760865b35ae89326f919bb85abc49372")}
ROOT="cache76a"
PART=6*1024*1024
SEEN=("Scatter","Thermal")


def catalog(home,p):
    name,pin=REPO[p]
    root=home/ROOT
    path=root/(p+".json")
    if not path.exists():
        source=home/"research76a"/(name.split("/")[-1]+".json")
        if not source.exists():
            url="https://hf-mirror.com/api/datasets/"+name+"?blobs=true"
            v=requests.get(url,timeout=(8,20))
            v.raise_for_status()
            d=v.json()
            assert d["sha"]==pin
            base=d["siblings"]
        else:
            d=ar.get(source)
            assert (d["repo"],d["rev"])==(name,pin)
            base=d["files"]
        files=[]
        for row in base:
            k=row["rfilename"]
            if p=="Arena":
                if not(k.startswith("test/seed=")and k.endswith("/run0001/output.nc")):continue
            elif k not in ("data/test/viscoelastic_instability_"+f+".hdf5"for f in ("CAR","EIT")):continue
            assert not ".."in k and row["lfs"]["size"]==row["size"]
            files.append(dict(origin=k,size=row["size"],sha=row["lfs"]["sha256"]))
        files.sort(key=lambda d:d["origin"])
        assert len(files)==(56 if p=="Arena"else 2)
        ar.put(path,dict(dataset=name,revision=pin,files=files))
    doc=ar.get(path)
    assert doc["revision"]==pin and doc["dataset"]==name
    return doc["files"]


def file(home,p,i):
    return home/ROOT/p/(str(i)+(".nc"if p=="Arena"else ".hdf5"if p=="Elastic"else ".bin"))


def sources(home):
    for p in REPO:
        name,rev=REPO[p]
        for i,t in enumerate(catalog(home,p)):
            yield p,i,dict(t,name=name,rev=rev,start=0,count=t["size"])
    counter=dict.fromkeys(SEEN,0)
    for f,j in well.cases():
        p=f.panel
        i=counter[p]
        counter[p]+=1
        stamp=home/well.ROOT/"proof"/(well.name(f,j)+".json")
        d=ar.get(stamp)
        cut=f.url.split("/datasets/")[1]
        name,rel=cut.split("/resolve/")
        rev,k=rel.split("/",1)
        a=f.offset+f.nt*f.frame*j
        count=f.frame*(max(well.END)+1)
        assert (rev,j,a,a+count)==(d["revision"],d["row"],d["start"],d["end"])
        yield p,i,dict(name=name,rev=rev,origin=k,size=f.size,sha=d["sha"],
                       start=a,count=count,row=j,proof=ar.stamp(stamp))
    assert tuple(counter.values())==well.COUNTS


def read(v,a,b):
    url="/datasets/"+v["name"]+"/resolve/"+v["rev"]+"/"+v["origin"]
    start=v["start"]
    for retry in range(8):
        try:
            host="hf-mirror.com"if retry<6 else "huggingface.co"
            headers={"Range":f"bytes={start+a}-{start+b-1}","Accept-Encoding":"identity"}
            with requests.get("https://"+host+url,stream=True,headers=headers,timeout=(9,55))as r:
                if r.status_code==429:
                    time.sleep(max(40.,float(r.headers.get("Retry-After","70"))))
                    continue
                assert r.url.startswith("https://")and r.status_code==206
                assert r.headers.get("Content-Range")==f"bytes {start+a}-{start+b-1}/{v['size']}"
                data=r.raw.read(b-a+1)
                assert len(data)==b-a
                return data
        except Exception as e:
            print("retry",v["origin"],a,retry,type(e).__name__,flush=True)
            if retry<7:time.sleep(1.5*retry+1)
    raise IOError((v["origin"],a,b))


def one(home,p,i,v,part):
    f=file(home,p,i)
    f.parent.mkdir(parents=True,exist_ok=True)
    if f.exists():return
    tmp=f.with_suffix(f.suffix+f".part{part}")
    a=part*PART
    b=min(v["count"],a+PART)
    if tmp.exists():
        assert tmp.stat().st_size==b-a
        return
    data=read(v,a,b)
    ar.write(tmp,data)


def assemble(home,p,i,v):
    path=file(home,p,i)
    if not path.exists():
        temp=path.with_suffix(path.suffix+".assembling")
        with open(temp,"wb")as f:
            for part in range((v["count"]+PART-1)//PART):
                q=path.with_suffix(path.suffix+f".part{part}")
                f.write(q.read_bytes())
        assert temp.stat().st_size==v["count"]and ar.stamp(temp)==v["sha"]
        os.replace(temp,path)
        for part in range((v["count"]+PART-1)//PART):
            path.with_suffix(path.suffix+f".part{part}").unlink()
    assert path.stat().st_size==v["count"]and ar.stamp(path)==v["sha"]


def download(home,idx):
    start=time.time()
    jobs=list(sources(home))
    assert len(jobs)==113
    queue=[]
    for p,i,v in jobs:
        if p=="Arena"and i==0:
            q=home/"research76a"/"arena_first.nc"
            if q.exists()and not file(home,p,i).exists():
                assert ar.stamp(q)==v["sha"]
                ar.write(file(home,p,i),q.read_bytes())
        for j in range((v["count"]+PART-1)//PART):
            if j%2==idx:queue.append((home,p,i,v,j))
    def fetch(k):one(*k)
    with ThreadPoolExecutor(5)as pool:
        for n,_ in enumerate(pool.map(fetch,queue),1):
            if n%25==0:print("received",idx,n,len(queue),round(time.time()-start,1),flush=True)
    print("end",idx,flush=True)


def combine(home):
    v=list(sources(home))
    for p,i,z in v:assemble(home,p,i,z)
    dest=home/ROOT/"inventory.json"
    ar.put(dest,dict(entries=v))
    print("inventory",len(v),ar.stamp(dest),flush=True)


if __name__=="__main__":
    step,path=sys.argv[1:]
    if step=="collect":combine(Path(path))
    elif step=="init":
        for src in REPO:catalog(Path(path),src)
        print("jobs",len(list(sources(Path(path)))),flush=True)
    else:download(Path(path),int(step))
