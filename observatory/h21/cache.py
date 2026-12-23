"""Curator downloads. Chunks assembled in order and SHA-checked before use."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,sys,time
from ..h15.ranges import request

RESOURCES={
"damped":("sogeeking/wave","758c061b711fdc49f585ebb8d31082c20719a96b","test.h5",1179774224,
          "44b0746de56fcff3860677a580c17d242e6748d47d63256128cb34af760405c8"),
"rb12":("ashiq24/Rayleigh_Benard_Convection","32d1ffbc8327e71ecbd31551addc2f6d0a36bd1f",
        "data/data_12e3.npz",196612974,"32f5af16269bc152a3d409b32ae2702dda033c3b3a115c0923dd78dd5d9a923a"),
"rb20":("ashiq24/Rayleigh_Benard_Convection","32d1ffbc8327e71ecbd31551addc2f6d0a36bd1f",
        "data/data_20e3.npz",197006198,"813975de613ceab97fee041c0bc34a2a6c00a5857ce52a10ec1e34d07577411d")}

def check(f,key):
    if f.stat().st_size!=RESOURCES[key][-2]:raise ValueError("length")
    dig=hashlib.sha256()
    with f.open("rb")as stream:
        for b in iter(lambda:stream.read(1<<22),b""):dig.update(b)
    if dig.hexdigest()!=RESOURCES[key][-1]:raise ValueError("file hash")

def fetch(folder,key,jobs=4):
    origin,rev,name,n,_=RESOURCES[key]
    url=f"https://huggingface.co/datasets/{origin}/resolve/{rev}/{name}"
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(key+Path(name).suffix)
    if dest.exists():
        check(dest,key)
        return dest
    chunk=8<<20
    start=time.monotonic()
    path=folder/(key+".part")
    size=path.stat().st_size if path.exists()else 0
    if size!=n and size%chunk:raise ValueError("interrupted block")
    def get(i):return request(url,i,min(chunk,n-i),n)[0]
    # At most 2*jobs responses outstanding at once.
    with ThreadPoolExecutor(jobs)as pool,path.open("ab")as stream:
        chunks=list(range(size,n,chunk))
        future={}
        for j,i in enumerate(chunks):
            for other in chunks[j:j+2*jobs]:
                if other not in future:future[other]=pool.submit(get,other)
            if stream.tell()!=i:raise ValueError("offset")
            stream.write(future.pop(i).result())
            if j%8==0:print(key,stream.tell(),n,round(time.monotonic()-start,1),flush=True)
    check(path,key)
    path.rename(dest)
    print("verified",key,n,flush=True)
    return dest

if __name__=="__main__":
    for key in sys.argv[2:]:fetch(Path(sys.argv[1]),key)
