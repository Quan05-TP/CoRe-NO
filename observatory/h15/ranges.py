"""Pinned public byte ranges with bounded retries, verified extent and local caching."""
import hashlib,json,os,time,threading,random
from pathlib import Path
import requests
import numpy as np

_sessions=threading.local()
def sha(b):
    return hashlib.sha256(b).hexdigest()

def put(path,body):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=body:
            raise ValueError("existing export differs "+str(path))
        return
    tmp=path.with_suffix(path.suffix+".%d.%d.tmp"%(os.getpid(),threading.get_ident()))
    tmp.write_bytes(body)
    tmp.replace(path)

def write(path,doc):
    put(path,(json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())

def request(url,offset,size,total=None,tries=7):
    if not hasattr(_sessions,"s"):
        _sessions.s=requests.Session()
    end=offset+size-1
    headers={"Range":f"bytes={offset}-{end}","Accept-Encoding":"identity"}
    for attempt in range(tries):
        try:
            with _sessions.s.get(url,stream=True,headers=headers,timeout=(12,45)) as r:
                cr=r.headers.get("Content-Range","").split("/")
                if r.status_code!=206 or len(cr)!=2 or cr[0]!=f"bytes {offset}-{end}":
                    raise ValueError("unexpected range response "+str(r.status_code))
                n=int(cr[1])
                if total is not None and total!=n:
                    raise ValueError("length changed")
                raw=r.raw.read(size+1)
                if len(raw)!=size:
                    raise ValueError("incomplete transfer")
                return raw,n
        except Exception as e:
            if attempt+1==tries:
                raise IOError(f"{url.split('/')[-1]} at {offset}+{size} {type(e).__name__}") from None
            time.sleep(min(12,1.5**attempt)+random.random())
    raise IOError("download")

def npfile(path,**kw):
    import io
    b=io.BytesIO()
    np.savez_compressed(b,**kw)
    put(path,b.getvalue())

def read(path):
    with np.load(path,allow_pickle=False) as g:
        return dict(g)
