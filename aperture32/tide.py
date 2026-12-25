"""TIDE curator. Only reduced measurements and separate outcomes persist."""
import json,time
import numpy as np
from numcodecs import blosc
import requests
from observatory.h15.ranges import sha,write,put
from inverse29.sampling import uniform,deposit,saved

DATA={
    "Tracer":("scalar_sc1","theta","d6ce3abda4c5e688d0ee9ae187385cf769408122",
              .1,.11,[72,222,366,511,652,784,884,1011]),
    "Buoyancy":("stratified_reb40","b","9c98b51380436a3f43650b037d80c6002a5ea2a7",
              .125,.135,[72,222,372,522,672,822,972,1122])}


def fetch(url,digest=None,size=None):
    for it in range(5):
        try:
            r=requests.get(url,timeout=(15,100))
            r.raise_for_status()
            b=r.content
            if size is not None and len(b)!=size:raise IOError("file size")
            if digest is not None and sha(b)!=digest:raise IOError("file digest")
            return b
        except (requests.RequestException,IOError)as error:
            if it==4:raise IOError("missing "+url.split("/")[-1])from None
            time.sleep((it+1)*1.5)


def prepare(root,name):
    case,field,ref,lo,hi,starts=DATA[name]
    repo=f"ydai17/TIDE-{case}_256_fp64"
    url=f"https://huggingface.co/datasets/{repo}/resolve/{ref}/"
    index=root/"metadata"/name
    def small(path):
        target=index/path
        if not target.exists():put(target,fetch(url+path))
        return target.read_bytes()
    seed,t=[np.frombuffer(blosc.decompress(small(key+"/0")),dt)
                for key,dt in (("seed","<i8"),("t","<f8"))]
    assert len(seed)==len(t) and np.isfinite(t).all()
    info=json.loads(small(field+"/.zarray"))
    assert info["shape"]==[len(t),256,256,256] and info["dtype"]=="<f4"
    assert info["chunks"]==[1,256,256,256] and info["order"]=="C"
    assert info["compressor"]["id"]=="blosc" and info["filters"]is None
    groups=[]
    for key in np.unique(seed):
        ids=np.flatnonzero(seed==key)
        assert np.all(np.diff(ids)==1) and np.all(np.diff(t[ids])>0)
        windows=np.lib.stride_tricks.sliding_window_view(ids,7)
        gaps=np.diff(t[windows],axis=1)
        ok=windows[((gaps>lo)&(gaps<hi)).all(1)]
        groups.append((int(key),ok[len(ok)//2]))
    assert [int(i[0])for k,i in groups]==starts
    catalogue=index/"catalogue.json"
    if not catalogue.exists():
        items={}
        addr=f"https://huggingface.co/api/datasets/{repo}/tree/{ref}/{field}?limit=1000"
        while addr:
            assert addr.startswith("https://huggingface.co/api/datasets/"+repo+"/tree/")
            r=requests.get(addr,timeout=30)
            r.raise_for_status()
            for obj in r.json():
                if obj["path"].endswith("/.zarray"):continue
                if not obj["path"].endswith(".0.0.0"):continue
                loc=int(obj["path"].split("/")[-1].split(".")[0])
                assert len(obj["lfs"]["oid"])==64 and obj["size"]==obj["lfs"]["size"]
                items[str(loc)]=[obj["size"],obj["lfs"]["oid"]]
            addr=r.links.get("next",{}).get("url")
        assert len(items)==len(seed)
        write(catalogue,items)
    table=json.loads(catalogue.read_bytes())
    keys=[]
    for k,ids in groups:
        record=[table[str(j)]for j in ids]
        keys.append((url,field,k,ids,t[ids],record))
    return keys


def planes(raw):
    for axis in range(3):
        p=np.moveaxis(raw,axis,0)
        for i in (32,96,160,224):
            for n in (256,128,64):
                a=128-n//2
                arr=p[i,a:a+n,a:a+n]
                h=uniform(n)
                yield f"{axis}_{i}_{n}",h@arr@h.T


def fragments(url,size,digest,cache,part=4*1024*1024):
    from observatory.h15.ranges import request
    # A verified frame alone reaches the decoder. Delete only these
    # temporary response fragments after checking the entire LFS object.
    target=cache/digest
    files=[]
    for start in range(0,size,part):
        p=target/(str(start)+".part")
        n=min(size-start,part)
        if not p.exists():put(p,request(url,start,n,size)[0])
        if p.stat().st_size!=n:raise IOError("fragment size")
        files.append(p)
    b=b"".join(p.read_bytes()for p in files)
    if len(b)!=size or sha(b)!=digest:raise IOError("frame digest")
    for p in files:p.unlink()
    return b


def reduce(root,name,args,workers=2,ranges=False):
    from concurrent.futures import ThreadPoolExecutor
    url,field,seed,ids,when,digests=args
    key=name+str(seed)
    folder=root/"records"
    if saved(folder,key):return
    def one(task):
        i,(size,digest)=task
        loc=url+f"{field}/{i}.0.0.0"
        if ranges:blob=fragments(loc,size,digest,root/"temporary")
        else:blob=fetch(loc,digest,size)
        a=np.frombuffer(blosc.decompress(blob),"<f4").reshape(256,256,256)
        assert np.isfinite(a).all()
        keys,values=zip(*planes(a))
        print(name,seed,i,size,flush=True)
        return keys,np.stack(values)
    with ThreadPoolExecutor(max_workers=workers)as pool:
        frames=list(pool.map(one,zip(ids,digests)))
    names,vals=zip(*frames)
    assert len(set(names))==1
    v=np.stack(vals,axis=1)
    assert v.shape==(36,7,20,20)
    deposit(folder,key,v,[key+"_"+s for s in names[0]],np.tile(when,(36,1)),
            source=url,field=field,group=seed,frames=ids.tolist(),digests=digests)


def run(root,workers=2,ranges=False):
    blosc.set_nthreads(1)
    for name in DATA:
        groups=prepare(root,name)
        print("verified metadata",name,len(groups),flush=True)
        for item in groups:reduce(root,name,item,workers,ranges)
