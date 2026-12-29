"""Prospective acquisition steward. Write only on the research filesystem."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor,as_completed
import sys,time,itertools,fcntl
from pathlib import Path
import numpy as np
import requests,h5py
from .data import ar,Ranges,MAX_PART,merge,design,CORE
from .finish_data import Continued

VOLUME={
    "MHD":("MHD_64","ede5ad0479ede939d5b0cc616e45fd9d3cbcb245",10),
    "Supernova":("supernova_explosion_64","319706c855f5701908874426aef4785367160938",37),
    "Cooling":("turbulence_gravity_cooling","0ba58e6bc59ab2a98ad36a62b69e6649d24789fa",27)}
PLANE={
    "Euler":("CE-KH","63e83848384792a8ac0653b7570a473e009867a6","data",715,5),
    "Shear":("NS-SL","9b53e617b014961dc34418414d7abcfe03c89996","velocity",1740,2)}
NAMES=tuple(VOLUME)+tuple(PLANE)
UNITS={p:(VOLUME[p][2]if p in VOLUME else 128)for p in NAMES}
GAP=14
BASE="raw62a"
SPLIT="split62a"


def catalog(p):
    group,v,*_=VOLUME[p] if p in VOLUME else PLANE[p]
    repo=("polymathic-ai/"if p in VOLUME else "camlab-ethz/")+group
    for i in range(10):
        try:
            host=("hf-mirror.com","huggingface.co")[i%2]
            url="https://"+host+"/api/datasets/"+repo
            obj=requests.get(url,timeout=(7,30)).json()
            assert obj["sha"]==v
            files=sorted(q["rfilename"]for q in obj["siblings"])
            if p in VOLUME:
                files=[t for t in files if t.endswith(".hdf5")and "/test/"in t]
                assert len(files)==UNITS[p]
            else:
                fn=PLANE[p][2]+"_0.nc"
                assert fn in files
                files=[fn]
            return [repo+"/resolve/"+v+"/"+f for f in files]
        except Exception as ex:
            if i==9:raise RuntimeError((p,type(ex).__name__))from None
            time.sleep(2+i)


class Public(Continued):
    def __init__(self,home,p,i,url):
        self.prefix=home/"range62a"/f"{p}{i:03d}"
        self.url=url
        self.shared=home/"index62a"/p if p in PLANE else None
        self.chunks={}
        self.pos=0
        self.memo={}
        a=self.prefix/"head.bin"
        f=a.with_suffix(".json")
        if not f.exists():
            for j in range(10):
                try:
                    host=("hf-mirror.com","huggingface.co")[j%2]
                    with requests.get("https://"+host+"/datasets/"+url,
                            headers={"Range":"bytes=0-65535","Accept-Encoding":"identity"},
                            timeout=(7,35),stream=True)as r:
                        assert r.status_code==206 and r.url.startswith("https://")
                        content=r.headers["Content-Range"]
                        assert content.startswith("bytes 0-65535/")
                        size=int(content.split("/")[-1])
                        head=r.raw.read(65537)
                        assert len(head)==65536 and head.startswith(b"\x89HDF")
                    ar.write(a,head)
                    ar.put(f,dict(url=url,size=size,sha=ar.sha(head)))
                    break
                except Exception as exc:
                    if j==9:raise OSError((p,i,type(exc).__name__)) from None
                    time.sleep(2+j)
        d=ar.get(f)
        self.size=d["size"]
        self.head=a.read_bytes()
        assert d["url"]==url and ar.sha(self.head)==d["sha"]
        self.chunks["0:65536"]=d["sha"]

    def part(self,pos,n):
        if self.shared is None or n!=131072 or pos%65536:
            return super().part(pos,n)
        # Only HDF5 index pages from the identical pinned file can be
        # shared. Synchronized by page, separate from sample storage.
        self.shared.mkdir(exist_ok=True,parents=True)
        previous=self.prefix
        try:
            self.prefix=self.shared
            with (self.shared/f"lock{pos}").open("ab")as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                return super().part(pos,n)
        finally:
            self.prefix=previous

    def readinto(self,b):
        # Use HDF5's native hyperslab index. Low-level enumeration can walk
        # every preceding chunk under the process-global HDF5 lock.
        if len(b)<=65536:return super().readinto(b)
        start=self.pos
        self.pos+=len(b)
        b[:]=self.segment(start,len(b))
        return len(b)

    def segment(self,start,n):
        return b"".join(self.part(start+i,min(n-i,MAX_PART))for i in range(0,n,MAX_PART))


def center(field,points,step):
    z=design(GAP)
    pos=np.asarray(points)[:,None,None,:]+step*z[None,:,:,:2]
    assert pos.min()>=0 and max(pos[...,0].max(),pos[...,1].max())<field.shape[1]
    loc=np.asarray(points)[:,None]+np.asarray(CORE)[None]*step
    x=field[z[None,:,:,2]+4,pos[...,0],pos[...,1]]
    y=field[4,loc[...,0],loc[...,1]]-field[3,loc[...,0],loc[...,1]]
    assert x.shape==(len(y),6,75)and y.shape==(len(y),16)
    assert np.array_equal(x[:,:,:27],np.broadcast_to(x[:,:1,:27],(len(y),6,27)))
    return x,y


def emit(field,p,i,r,e,j):
    options=[(1,(20,32,44))] if p in VOLUME else [(1,(32,96)),(2,(64,)),(3,(64,))]
    for t in range(2):
        for pitch,xy in options:
            points=list(itertools.product(xy,repeat=2))
            x,y=center(field[t:t+5],points,pitch)
            def ids(k):return np.full(len(x),k,"i2")
            yield dict(x=x,y=y,era=ids(e),pitch=ids(pitch),cluster=ids(i),
                       slice=ids(j),row=ids(r),window=ids(t))


def blocks(source,p,i):
    out=[]
    labels=[]
    with h5py.File(source,"r")as h:
        if p in VOLUME:
            d=h["t0_fields/density"]
            assert d.dtype.str=="<f4"and d.chunks is None and d.shape[2:]==(64,64,64)
            assert len(d.shape)==5 and d.shape[1]>=16
            t=d.shape[1]
            for r in range(d.shape[0]):
                for e,start in enumerate((t//5,t//2)):
                    a=source.read_frames(d,r,start,6)
                    labels.append(dict(row=r,time=start,digest=ar.sha(a.tobytes())))
                    for j in (20,32,44):
                        out.extend(emit(a[:,:,:,j],p,i,r,e,j))
        else:
            ds,v,name,n,c=PLANE[p]
            d=h[name]
            assert d.shape==(n,21,c,128,128)and d.dtype.str=="<f4"
            assert d.chunks==(1,1,c,128,128) and d.compression is None
            r=n-128+i
            for e,start in enumerate((4,10)):
                a=d[r,start:start+6,0,:,:]
                assert a.shape==(6,128,128)
                labels.append(dict(row=r,time=start,digest=ar.sha(a.tobytes())))
                out.extend(emit(a,p,i,r,e,-1))
        shape=d.shape
    return merge(out),labels,shape


def item(home,p,i,url):
    f=home/BASE/f"{p}{i:03d}.npz"
    meta=f.with_suffix(".json")
    if not meta.exists():
        source=Public(home,p,i,url)
        a,labels,shape=blocks(source,p,i)
        assert np.all(a["cluster"]==i)
        assert len(a["x"])==(108*shape[0]if p in VOLUME else 24)
        h=ar.pack(f,**a)
        ar.put(meta,dict(p=p,i=i,url=url,size=source.size,chunks=source.chunks,
                    records=labels,shape=shape,sha=h))
    obj=ar.get(meta)
    assert (obj["p"],obj["i"],obj["url"])==(p,i,url)
    assert ar.stamp(f)==obj["sha"]
    return obj


def seal(home):
    reg={}
    hashes={}
    duplicates=[]
    for p in NAMES:
        rows=[]
        proof=[]
        for i in range(UNITS[p]):
            f=home/BASE/f"{p}{i:03d}.npz"
            rec=ar.get(f.with_suffix(".json"))
            assert rec["i"]==i and rec["p"]==p
            for b in rec["records"]:
                k=b["digest"]
                who=(p,i,b["row"],b["time"])
                if k in hashes:duplicates.append([hashes[k],who])
                hashes[k]=who
            proof.append(rec)
            rows.append(ar.load(f,rec["sha"]))
        z=merge(rows)
        x=z.pop("x")
        assert set(z)=={"y","pitch","era","cluster","slice","row","window"}
        assert x.shape==(len(z["y"]),6,75) and np.all(x[:,:,:27]==x[:,:1,:27])
        assert np.array_equal(np.unique(z["cluster"]),np.arange(UNITS[p]))
        hp=ar.pack(home/"pilot62a"/(p+".npz"),v=x[:,0,:27])
        hx=ar.pack(home/"extra62a"/(p+".npz"),v=x[:,:,27:])
        hy=ar.pack(home/"answer62a"/(p+".npz"),**z)
        path=home/SPLIT/(p+".json")
        ar.put(path,proof)
        reg[p]=dict(groups=UNITS[p],count=len(x),pilot=hp,extra=hx,answer=hy,
                    records=[q["records"]for q in proof],origin=ar.stamp(path))
        print("reserved",p,len(x),UNITS[p],flush=True)
    f=home/SPLIT/"manifest.json"
    ar.put(f,dict(panels=reg,duplicates=duplicates,gap=GAP))
    print("seal",ar.stamp(f),len(hashes),"duplicates",len(duplicates),flush=True)


def acquire(home,p,i,url):
    for it in range(3):
        try:
            item(home,p,i,url)
            return
        except (OSError,RuntimeError)as exc:
            print("retry",p,i,it,type(exc).__name__,flush=True)
            if it==2:raise


def collect(home,dest,slot):
    with ThreadPoolExecutor(4)as pool:
        urls=dict(zip(NAMES,pool.map(catalog,NAMES)))
    with ProcessPoolExecutor(4)as pool:
        calls={}
        def work(p,i):
            job=pool.submit(acquire,home,p,i,urls[p][i if p in VOLUME else 0])
            calls[job]=(p,i)
        for p in ("Euler","Shear","MHD"):
            work(p,slot)
        for p in ("Cooling","Supernova","MHD","Euler","Shear"):
            for i in range(slot,UNITS[p],8):
                if p in ("Euler","Shear","MHD")and i==slot:continue
                work(p,i)
        issues=[]
        for f in as_completed(calls):
            p,i=calls[f]
            try:
                f.result()
                print("complete",p,i,flush=True)
            except Exception as ex:
                print("failed",p,i,type(ex).__name__,str(ex)[:70],flush=True)
                issues.append(f)
        if issues:issues[0].result()
    ar.put(dest/f"done{slot}.json",dict(slot=slot,items=list(calls.values())))
    if slot==0:
        for _ in range(3600):
            if all((dest/f"done{k}.json").is_file()for k in range(8)):break
            time.sleep(5)
        else:raise TimeoutError("missing inputs")
        seal(home)
    print("end",slot,flush=True)


if __name__=="__main__":
    folder,slot,home=sys.argv[1:]
    if folder=="seal":seal(Path(home))
    else:collect(Path(home),Path(folder),int(slot))
