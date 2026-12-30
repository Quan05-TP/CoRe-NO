"""Optional streaming worker for later files, with digest-checked publication."""
import os,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from .fetch71 import RECORD,FILES,SOURCE
from .vault68 import BLOCK,digest


def fetch(root,name):
    path=root/name
    part=root/(name+".partial")
    buf=root/(name+".stream")
    size,md5=FILES[name]
    if path.exists() or buf.exists() or (part.exists() and part.stat().st_size>0):return
    url="https://zenodo.org/records/"+RECORD+"/files/"+name
    with requests.get(url,stream=True,headers={"Accept-Encoding":"identity"},timeout=(25,150))as r:
        r.raise_for_status()
        if not (r.url.startswith("https://")and r.status_code==200):return
        start=time.monotonic()
        step=0
        with buf.open("xb")as f:
            while f.tell()<size:
                # A chunked response may be fragmented at arbitrary boundaries.
                data=r.raw.read(min(BLOCK,size-f.tell()))
                if not data:raise IOError("truncated stream")
                f.write(data)
                if f.tell()>=step:
                    print(name,f.tell(),round(time.monotonic()-start,2),flush=True)
                    step+=256*1024**2
            if r.raw.read(1):raise ValueError("overlong file")
    if buf.stat().st_size!=size or digest(buf,"md5")!=md5:raise ValueError("digest")
    try:os.link(buf,path)
    except FileExistsError:assert digest(path,"md5")==md5
    buf.unlink()
    print("verified",name,flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])/SOURCE
    with ThreadPoolExecutor(max_workers=2)as pool:
        list(pool.map(lambda f:fetch(root,f),reversed(tuple(FILES)[3:])))
