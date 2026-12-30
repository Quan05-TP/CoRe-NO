"""Read provider data directly into the experiment volume, verify before use."""
import os,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from .vault68 import digest,read_part
from .registry import ar

ROOT="records73a"
FILES={
 "chirp.mat":("19109522",935854047,"af21166b4da8d5405b9d3a67e830ba0e"),
 "10um-DATA.rar":("14998599",8699719528,"41601f8c438f295cc51d01a5a6f42fa4"),
 "5um-DATA.rar":("14998599",24441546981,"db183c9fae1c01e42c54a682ff1efbfa")}
CHUNK=32*1024**2


def urls(name):
    r=FILES[name][0]
    return ["https://zenodo.org/records/"+r+"/files/"+name,
            "https://zenodo.org/api/records/"+r+"/files/"+name+"/content"]


def meta(name):
    r,size,md5=FILES[name]
    z=requests.get("https://zenodo.org/api/records/"+r,timeout=(20,45))
    z.raise_for_status()
    item=z.json()
    assert item["metadata"]["license"]["id"]=="cc-by-4.0"
    f=next(x for x in item["files"]if x["key"]==name)
    assert f["size"]==size and f["checksum"]=="md5:"+md5
    return dict(name=name,record=r,size=size,md5=md5)


def fetch(home,name):
    root=home/ROOT
    root.mkdir(exist_ok=True)
    info=meta(name)
    size=info["size"]
    dest=root/name
    tmp=root/(name+".partial")
    start=time.monotonic()
    if not dest.exists():
        attempts=0
        with tmp.open("ab")as out:
            while out.tell()<size:
                lo=out.tell()
                if attempts>=4:
                    hi=min(lo+CHUNK,size)
                    out.write(read_part(urls(name),lo,hi,size))
                    out.flush()
                    if hi//CHUNK%4==0:print("progress",name,hi,size,flush=True)
                    continue
                try:
                    hdr={"Accept-Encoding":"identity"}
                    if lo:hdr["Range"]="bytes="+str(lo)+"-"
                    with requests.get(urls(name)[attempts%2],stream=True,headers=hdr,timeout=(20,90))as q:
                        if q.status_code==429:
                            time.sleep(max(45.,float(q.headers.get("Retry-After",90))))
                        q.raise_for_status()
                        assert q.url.startswith("https://")and q.status_code==(206 if lo else 200)
                        if lo:assert q.headers["Content-Range"]==f"bytes {lo}-{size-1}/{size}"
                        while out.tell()<size:
                            part=q.raw.read(min(CHUNK,size-out.tell()))
                            if not part:raise OSError("short read")
                            out.write(part)
                            out.flush()
                            if out.tell()//CHUNK%4==0:
                                print("progress",name,out.tell(),size,round(time.monotonic()-start),flush=True)
                except Exception as exc:
                    if isinstance(exc,(KeyboardInterrupt,MemoryError)):raise
                    print("retry",name,out.tell(),type(exc).__name__,flush=True)
                    attempts+=1
                    time.sleep(4*attempts)
        assert tmp.stat().st_size==size and digest(tmp,"md5")==info["md5"]
        os.link(tmp,dest)
        tmp.unlink()
    assert dest.stat().st_size==size and digest(dest,"md5")==info["md5"]
    info["sha256"]=digest(dest)
    ar.put(root/(name+".json"),info)
    print("complete",name,info["sha256"],flush=True)


if __name__=="__main__":
    home=Path(sys.argv[1])
    with ThreadPoolExecutor(max_workers=3)as pool:
        list(pool.map(lambda name:fetch(home,name),sys.argv[2:]or tuple(FILES)))
