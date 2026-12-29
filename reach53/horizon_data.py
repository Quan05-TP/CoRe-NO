"""Curator-only pinned range reads. No field processing on the SSH controller."""
import io,itertools,sys,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import dataclass,asdict
from pathlib import Path
import requests,h5py
import numpy as np
from . import archive
from .aperture import available,contract,start,N,GAPS,COMMON,CORE
from .rim_plan import sites

SMOKE=tuple("""144307_0.23271 198010_0.20486 238834_0.20075 296423_0.22659
337393_0.23537 391455_0.29051 392020_0.21590 415374_0.21106 431752_0.37519
452245_0.21521 471651_0.27874 496019_0.36588 540888_0.28102 600790_0.26581
61749_0.20788 646044_0.28534 795128_0.24188 806439_0.22219 891593_0.25952
950647_0.24417""".split())
PARAM=tuple(a+"_Prandtl_"+b for a in ("1e6","1e7","1e8","1e9","1e10")
            for b in ("1","2","5","10","1e-1","2e-1","5e-1"))
BASE="https://huggingface.co/datasets/"
WELL=BASE+"polymathic-ai/"
PANELS=("Scatter","Maze","Plume","Thermal","Rolls")
COUNTS=(100,100,160,175,48)
UNITS=(100,100,20,35,24)
WINDOWS=(2700,2700,2400,3150,3456)
SAMPLES=tuple(itertools.product((36000,55000,87500,131000,178000,207000),(.97,1.59,2.61,3.39),range(2)))


@dataclass(frozen=True)
class File:
    panel:str
    pos:int
    url:str
    key:str
    rows:int
    nt:int
    first:int
    h:int
    w:int
    offset:int
    size:int
    dtype:str="<f4"

    @property
    def frame(self):return self.h*self.w*np.dtype(self.dtype).itemsize

    @property
    def end(self):return self.offset+self.rows*self.nt*self.frame

    @property
    def tag(self):return self.panel+str(self.pos)


def inventory():
    for name,group,chunk,rev,n,first,total in (
        ("Scatter","inclusions",35,"c17cd1d16fd351594ccea628e575650b404c4a91",102,44,8111783936),
        ("Maze","maze",16,"8df383a3223f40f7ce66fe77b4ff4d7006dbc272",202,94,15980298240)):
        a="acoustic_scattering_"+group
        url=WELL+a+"/resolve/"+rev+"/data/valid/"+a+f"_chunk_{chunk}.hdf5"
        yield File(name,chunk,url,"t0_fields/pressure",100,n,first,256,256,50331648,total)
    for j,k in enumerate(SMOKE):
        u=BASE+"pdearena/NavierStokes-2D-conditoned/resolve/777ab1693937a050f4e22c271c4c4797b24952ab/"
        yield File("Plume",j,u+"NavierStokes2D_train_"+k+"_32.h5","train/u",
                   32,56,25,128,128,5384,704729352,"<f8")
    for j,k in enumerate(PARAM):
        u=WELL+"rayleigh_benard/resolve/10e143ebedae8a9b1c699b95d5b1eb8feaae09b5/data/valid/"
        yield File("Thermal",j,u+"rayleigh_benard_Rayleigh_"+k+".hdf5",
                   "t0_fields/buoyancy",5,200,94,512,128,16777216,1082130432)


def work(f):
    for j in (range(16,24)if f.panel=="Plume" else range(f.rows)):
        if f.panel=="Plume":i=8*f.pos+j-16
        elif f.panel=="Thermal":i=5*f.pos+j
        else:i=j
        yield i,j,f.pos if f.panel in ("Thermal","Plume")else j


def read(f,pos,n,retries=5):
    assert f.url.startswith(BASE) and 0<=pos<pos+n<=f.size and n<=2097152
    for it in range(retries):
        try:
            end=pos+n-1
            host=f.url.replace("https://huggingface.co/","https://hf-mirror.com/")
            with requests.get(host,timeout=(8,30),stream=True,headers={
                 "Range":f"bytes={pos}-{end}","Accept-Encoding":"identity"})as r:
                if (r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {pos}-{end}/{f.size}"
                    or not r.url.startswith("https://")):raise OSError(f"invalid response {r.status_code}")
                v=r.raw.read(n+1)
                if len(v)!=n:raise OSError("truncated")
                return v
        except (requests.RequestException,OSError,ValueError,RuntimeError)as e:
            if it+1==retries:raise OSError((f.tag,pos,n,type(e).__name__))from None
            time.sleep(min(10,1.5**it))


class Metadata(io.RawIOBase):
    def __init__(self,f):
        self.f=f
        self.pos=0
        self.head=read(f,0,min(65536,f.offset))
        self.extra={}

    def seek(self,pos,whence=0):
        self.pos=(0,self.pos,self.f.size)[whence]+pos
        return self.pos

    def tell(self):return self.pos

    def readinto(self,b):
        n=len(b)
        pos=self.pos
        f=self.f
        if pos+n<=len(self.head):v=self.head[pos:pos+n]
        elif pos<f.offset<pos+n and len(self.head)==f.offset:v=self.head[pos:].ljust(n,b"\0")
        else:
            if n>65536 or not(pos+n<=f.offset or pos>=f.end):raise ValueError((f.tag,pos,n))
            if (pos,n)not in self.extra:self.extra[pos,n]=read(f,pos,n)
            v=self.extra[pos,n]
        b[:]=v
        self.pos+=n
        return n


def continuous_time(t):
    # Short viscoelastic test files contain cadence 1 or 4 and repeated times.
    if len(t)==20:
        step=np.median(np.diff(t))
        assert step>0.
        choices=[k for k in sorted(range(14),key=lambda k:(abs(k-7),k))
                 if np.max(np.abs(np.diff(t[k:k+7])/step-1.))<.01]
        if not choices:raise ValueError("no regular short segment")
        return choices[0]
    # Use only the clock. Prefer a complete 7-frame segment near the middle.
    choices=[k for k in sorted(range(10,45),key=lambda k:(abs(k-24),k))
             if np.max(np.abs(np.diff(t[k:k+7])-1.))<.01]
    if not choices:raise ValueError("no regular seven-frame interval")
    return choices[0]


def header(root,f):
    p=root/"headers"/(f.tag+".json")
    if p.exists():
        assert archive.get(p)["file"]==asdict(f)
        return
    s=Metadata(f)
    with h5py.File(s,"r")as h:
        z=h[f.key]
        assert z.shape==(f.rows,f.nt,f.h,f.w) and z.dtype.str==f.dtype
        assert z.id.get_offset()==f.offset and not z.chunks
        if f.panel=="Plume":
            table=h[f.key.split("/")[0]]
            t=table["t"][:]
            assert t.shape==(f.rows,f.nt) and np.all(t==t[:1])
            t=t[0]
            b=table["buo_y"][:]
            target=.5 if f.key in ("test/u","valid/u")else float(SMOKE[f.pos].split("_")[-1])
            assert (b==b.flat[0]).all()and round(float(b.flat[0]),5)==target
        else:t=h["dimensions/time"][:]
        if f.panel=="Elastic":
            assert t.shape==(f.rows,f.nt)and np.isfinite(t).all()
            for a in t:continuous_time(a)
        else:assert t.shape==(f.nt,)and np.all(np.diff(t)>0)
    archive.put(p,dict(file=asdict(f),clock=t.tolist(),head=archive.sha(s.head),
            meta=[[a,n,archive.sha(q)]for (a,n),q in sorted(s.extra.items())]))


def extract(u,t,centers,pitch,scale,periodic=False):
    q=np.array(sites()+list(CORE))
    pos=np.asarray(centers)[:,None]+pitch*q
    h,w=u.shape[1:]
    if periodic:pos[...,0]%=h
    assert pos.min()>=0 and (pos<np.array([h,w])).all()
    v=u[:,pos[...,0],pos[...,1]].transpose(1,0,2)
    assert v.shape[1:]==(5,len(q))and len(t)==5
    diff=np.diff(t)
    assert diff.min()>0.
    return dict(pool=available(v[:,:,:-16].astype("f")),
                y=(v[:,4,-16:]-v[:,3,-16:]).astype("f"),
                scale=np.full(len(v),scale,dtype="i2"),dt=np.full(len(v),diff.mean(),"f"),
                clock_error=np.full(len(v),np.max(abs(diff/diff.mean()-1.)),"f"))


def merge(q):
    q=list(q)
    assert q and all(set(w)==set(q[0])for w in q)
    return {k:np.concatenate([w[k]for w in q])for k in sorted(q[0])}


def save(root,panel,i,cluster,meta,x):
    name=panel+str(i)
    h=archive.pack(root/"records"/(name+".npz"),**x)
    archive.put(root/"proof"/(name+".json"),dict(info=meta,panel=panel,index=i,unit=cluster,
                                               n=len(x["y"]),record=h))


def exists(root,panel,i):
    f=root/"proof"/(panel+str(i)+".json")
    if not f.exists():return False
    z=archive.get(f)
    assert (z["index"],z["panel"])==(i,panel)
    assert archive.stamp(root/"records"/(f.stem+".npz"))==z["record"]
    return True


def collect(root,f,i,j,cluster):
    if exists(root,f.panel,i):return
    p=root/"headers"/(f.tag+".json")
    z=archive.get(p)
    assert z["file"]==asdict(f)
    base=f.offset+f.frame*f.nt*j
    ranges=[]
    def span(s,n):
        if n*f.frame>2097152:
            assert n>1
            return span(s,n//2)+span(s+n//2,n-n//2)
        pos=base+s*f.frame
        try:data=read(f,pos,n*f.frame,retries=4)
        except OSError:
            if n==1:raise
            return span(s,n//2)+span(s+n//2,n-n//2)
        ranges.append([pos,len(data),archive.sha(data)])
        return data
    initial=archive.sha(span(0,1))
    clock=np.asarray(z["clock"])
    if f.panel=="Elastic":
        clock=clock[j]
        first=continuous_time(clock)
    else:first=f.first
    b=span(first,7)
    y=np.frombuffer(b,dtype=f.dtype).reshape(7,f.h,f.w)
    t=clock[first:first+7]
    assert np.isfinite(y).all()
    def windows():
        for scale in ((1,3,6)if f.panel in ("Scatter","Maze","Jump","Elastic")else (1,3)):
            def positions(k):return (k//4,k*3//4)if 18*scale<=k//4 else (k//2,)
            centers=list(itertools.product(positions(f.h),positions(f.w)))
            for j0 in range(3):
                yield extract(y[j0:j0+5],t[j0:j0+5],centers,scale,scale)
    save(root,f.panel,i,cluster,dict(url=f.url,row=j,first=first,initial=initial,
         block=archive.sha(b),ranges=ranges,head=archive.stamp(p)),merge(windows()))


def download(root,slot,inventory=inventory,work=work):
    # Parallelize metadata and target retrieval separately. Never change a failed row.
    assert slot in (0,1)
    for mode in ("header","field"):
        todo=[]
        for f in inventory():
            for i,j,c in work(f):
                if i%2!=slot:continue
                if mode=="header":
                    if f.pos%2==slot:todo.append((header,(root,f)))
                    break
                todo.append((collect,(root,f,i,j,c)))
        if mode=="field":
            until=time.monotonic()+900
            while not all((root/"headers"/(f.tag+".json")).exists()for f in inventory()):
                if time.monotonic()>until:raise TimeoutError("incomplete metadata")
                time.sleep(2)
        for attempt in range(3):
            failed=[]
            with ThreadPoolExecutor(5)as ex:
                futures={ex.submit(op,*args):(op,args)for op,args in todo}
                for k,r in enumerate(as_completed(futures)):
                    try:r.result()
                    except Exception as e:
                        op,args=futures[r]
                        print("error",mode,args[1].tag,args[2:4],type(e).__name__,str(e)[:132],flush=True)
                        failed.append((op,args))
                    if k%20==19:print("progress",mode,k+1,len(todo),len(failed),flush=True)
            if not failed:break
            todo=failed
        if failed:raise RuntimeError((mode,len(failed)))
        print("complete",mode,slot,flush=True)


if __name__=="__main__":download(Path(sys.argv[1]),int(sys.argv[2]))
