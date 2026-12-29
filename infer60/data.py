"""Read pinned public archives on the cluster. No numerical data on the controller."""
import concurrent.futures as cf
from collections import Counter
from pathlib import Path
import io, itertools, sys, time
import h5py
import requests
from urllib3.exceptions import HTTPError as TransportError
import numpy as np
from reach53 import archive as ar
from reach53.aperture import design, GAPS, CORE

PDE="thuerey-group/pde-transformer-ape2d-full/resolve/fa711d56a1a58705c3d8e889830b459fd92733f0/"
EM="pdearena/Maxwell-3D/resolve/945a09ca69064ecd588da832c783794dd852680e/Maxwell3D_test_"
STEMS=("kdv","ks","sh","hyp","fisher")
SHARDS=(126488,142303,144507,146442,153464,190839,19324,198210,
        234661,239034,296623,305136,337593,350240,354548,373530)
PANELS=STEMS+("Maxwell",)
SIZE=128
PRIORS=472
MAX_PART=2**21


def url(stem,k):
    if stem=="Maxwell":return EM+str(SHARDS[k])+".h5",314575504
    assert stem in STEMS and 0<=k<SIZE
    return PDE+stem+".hdf5",9438436432 if stem=="kdv" else 4719844432


class Ranges(io.RawIOBase):
    """HDF5 metadata and contiguous field slices. Validate every range."""
    def __init__(self,stem,k):
        self.url,self.size=url(stem,k)
        self.pos=0
        self.chunks={}
        self.memo={}
        self.head=self.part(0,65536)

    def part(self,pos,n):
        assert 1<=n<=MAX_PART and 0<=pos<=self.size-n
        end=pos+n-1
        for it in range(9):
            try:
                host="huggingface.co" if it in (2,5) else "hf-mirror.com"
                u="https://"+host+"/datasets/"+self.url
                with requests.get(u,headers={"Range":f"bytes={pos}-{end}",
                      "Accept-Encoding":"identity"},timeout=(8,60),stream=True) as s:
                    assert s.url.startswith("https://")
                    if (s.status_code!=206 or
                        s.headers.get("Content-Range")!=f"bytes {pos}-{end}/{self.size}"):
                        raise OSError(f"unexpected range {s.status_code}")
                    v=s.raw.read(n+1)
                    if len(v)!=n:raise OSError("short read")
                self.chunks[f"{pos}:{n}"]=ar.sha(v)
                return v
            except (requests.RequestException,ValueError,RuntimeError,OSError,TransportError) as exc:
                if it==8:raise OSError((self.url,pos,n,type(exc).__name__)) from None
                time.sleep(min(12.,1.6**it))
        raise AssertionError

    def tell(self):return self.pos

    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,self.size)[whence]+offset
        return self.pos

    def readinto(self,b):
        pos=self.pos
        self.pos+=len(b)
        assert 0<len(b)<=65536
        if self.pos<=len(self.head):
            b[:]=self.head[pos:self.pos]
        else:
            j=(pos//65536)*65536
            e=min(self.size,j+131072)
            if j not in self.memo:self.memo[j]=self.part(j,e-j)
            b[:]=self.memo[j][pos-j:self.pos-j]
        return len(b)

    def read_frames(self,d,k,t,n):
        # (row,time,xyz,3) on Maxwell, (time,channels,x,y) on APE2D.
        skip=int(np.prod(d.shape[1:])) if k is None else int(np.prod(d.shape[2:]))
        elt=d.dtype.itemsize
        first=t if k is None else k*d.shape[1]+t
        p=d.id.get_offset()+first*skip*elt
        z=n*skip*elt
        b=b"".join(self.part(p+i,min(z-i,MAX_PART)) for i in range(0,z,MAX_PART))
        return np.frombuffer(b,dtype=d.dtype).reshape((n,)+d.shape[1 if k is None else 2:])


def layout(panel,g):
    coords=design(g).copy()
    if panel=="Maxwell":
        assert g==8
        xy=coords[:,:,:2]
        xy[xy==-18]=-15
        xy[xy==17]=14
        assert np.abs(xy+.5).max()<=15.5
    for row in coords:
        assert len(set(map(tuple,row)))==75
        assert np.abs(row[:,:2]+.5).max(1).min()>=g+1.5
    return coords


def gaps(stem):
    return (8,) if stem=="Maxwell" else GAPS


def extract(stem,a,points,pitch):
    assert a.ndim==3 and len(a)==5
    xy=np.asarray(points)[:,None]+np.asarray(CORE)[None]*pitch
    y=a[-1,xy[...,0],xy[...,1]]-a[-2,xy[...,0],xy[...,1]]
    reads=[]
    for g in gaps(stem):
        plan=layout(stem,g)
        pos=np.asarray(points)[:,None,None]+pitch*plan[None,:,:,:2]
        assert pos.min()>=0 and pos.max()<a.shape[1]
        x=a[plan[None,:,:,2]+4,pos[...,0],pos[...,1]].astype("f")
        assert np.all(x[:,:,:27]==x[:,:1,:27])
        reads.append(x)
    return np.stack(reads,axis=1),y.astype("f")


def windows(stem,block,era):
    em=stem=="Maxwell"
    slots=((1,(16,)),) if em else ((1,(64,192)),(3,(64,192)),(6,(128,)))
    buf=[]
    for pitch,xy in slots:
        pos=list(itertools.product(xy,repeat=2))
        for i in range(len(block)-4):
            x,y=extract(stem,block[i:i+5],pos,pitch)
            buf.append(dict(x=x,y=y,pitch=np.full(len(x),pitch,"i2"),
                            era=np.full(len(x),era,"i2")))
    return merge(buf)


def merge(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def pde(v,j,stem):
    count=2 if stem=="kdv" else 1
    idx=PRIORS+j
    with h5py.File(v,"r") as h:
        group=h["sims"]
        assert len(group)==600
        d=group[f"sim{idx}"]
        assert d.shape==(30,count,256,256) and d.dtype.str=="<f4" and d.chunks is None
        first=v.read_frames(d,None,0,1)
        field=[v.read_frames(d,None,t,7) for t in (5,19)]
        off=d.id.get_offset()
        seed=str(d.attrs.get("Seed","unknown"))
    a=merge([windows(stem,b[:,0],t) for t,b in enumerate(field)])
    assert len(a["y"])==54
    return a,dict(initial=[ar.sha(first.tobytes())],block=[ar.sha(np.stack(field).tobytes())],
                  row=idx,seed=seed,offset=off)


def maxwell(v,j,stem):
    buf,first,hashes=[],[],[]
    with h5py.File(v,"r") as h:
        d=h["test/d_field"]
        assert d.shape==(25,8,32,32,32,3) and d.dtype.str=="<f8" and d.chunks is None
        off=d.id.get_offset()
        for k in range(25):
            field=v.read_frames(d,k,0,8)
            first.append(ar.sha(field[0].tobytes()))
            hashes.append(ar.sha(field.tobytes()))
            a=merge([windows(stem,field[:,:,:,z,0],z) for z in (10,16,22)])
            assert len(a["y"])==12
            buf.append(a)
    return merge(buf),dict(initial=first,block=hashes,shard=SHARDS[j],offset=off)


def item(root,stem,j):
    name=f"{stem}{j:03d}"
    file=root/"raw60a"/(name+".npz")
    meta=file.with_suffix(".json")
    if not meta.exists():
        v=Ranges(stem,j)
        a,proof=(maxwell if stem=="Maxwell" else pde)(v,j,stem)
        stamp=ar.pack(file,**a)
        ar.put(meta,dict(stem=stem,unit=j,url=v.url,bytes=v.size,proof=proof,
                         chunks=v.chunks,stamp=stamp))
    doc=ar.get(meta)
    assert (doc["stem"],doc["unit"],doc["url"],doc["stamp"])==(stem,j,url(stem,j)[0],ar.stamp(file))
    print("fetched",stem,j,time.time(),flush=True)
    return doc


def count(stem):return len(SHARDS) if stem=="Maxwell" else SIZE


def collect(root,slot):
    assert slot in range(8)
    tasks=[(s,i) for i in range(slot,SIZE,8) for s in STEMS]+[("Maxwell",i) for i in range(slot,len(SHARDS),8)]
    with cf.ThreadPoolExecutor(3)as pool:
        futures={pool.submit(item,root,s,i):(s,i) for s,i in tasks}
        errors=[]
        for f in cf.as_completed(futures):
            try:f.result()
            except Exception as e:
                errors.append(futures[f])
                print("error",futures[f],type(e).__name__,str(e)[:150],flush=True)
    if errors:raise RuntimeError(errors)
    print("end",slot,flush=True)


def seal(home):
    summary={}
    initial,blocks=[],[]
    for s in PANELS:
        entries=[]
        buf=[]
        for j in range(count(s)):
            base=home/"raw60a"/f"{s}{j:03d}.npz"
            e=ar.get(base.with_suffix(".json"))
            assert (e["stem"],e["unit"],e["url"])==(s,j,url(s,j)[0])
            a=ar.load(base,e["stamp"])
            a["cluster"]=np.full(len(a["x"]),j,"i4")
            entries.append(e)
            buf.append(a)
        src=home/"split60a"/f"{s}.json"
        ar.put(src,entries)
        x=merge(buf)
        obs=x.pop("x").transpose(1,0,2,3)
        assert obs.shape==(len(gaps(s)),count(s)*(54 if s!="Maxwell" else 300),6,75)
        pilot=obs[:,:,0,:27].copy()
        assert np.all(pilot[:,:,None]==obs[:,:,:,:27])
        fn=s+".npz"
        first=[h for r in entries for h in r["proof"]["initial"]]
        records=[h for r in entries for h in r["proof"]["block"]]
        initial.extend(first)
        blocks.extend(records)
        summary[s]=dict(
            pilot=ar.pack(home/"pilot60a"/fn,x=pilot),
            extra=ar.pack(home/"extra60a"/fn,x=obs[:,:,:,27:]),
            answer=ar.pack(home/"answer60a"/fn,**x),
            records=len(records),windows=len(x["y"]),groups=count(s),source=ar.stamp(src),
            distinct_start=len(set(first)),distinct_sequence=len(set(records)),
            common_initial_max=max(Counter(first).values()),gaps=list(gaps(s)))
    dup=dict(repeated_first=len(initial)-len(set(initial)),
             repeated_sequence=len(blocks)-len(set(blocks)))
    target=home/"split60a"/"manifest.json"
    ar.put(target,dict(panels=summary,overlap=dup,eligible=dup["repeated_sequence"]==0))
    print("sealed",ar.stamp(target),dup,flush=True)
    for k,v in summary.items():print(k,v["records"],v["distinct_start"],v["distinct_sequence"])


if __name__=="__main__":
    if sys.argv[1]=="seal":seal(Path(sys.argv[2]))
    else:collect(Path(sys.argv[3]),int(sys.argv[2]))
