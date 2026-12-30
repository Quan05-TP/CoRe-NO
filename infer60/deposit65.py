"""Public test archives. Download only in the registered compute workspace."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time, io, sys
import h5py
import numpy as np
import requests
from reach53 import archive as ar
from reach53.aperture import CORE, design

REPOS = {"Pulse":["edgarmoreau/cardiac-ep-2d","d0e16188b57be192ef94bce9a8f63adec0a61d34"],"Ferro":["matthewju/ferroelectric-tdgl-bench","5c41c578f086ce1dfc2118ba11e79ae6b9a34595"],"Dendrite":["ArcueidCroft/MicroEvoEval","0c600bf28d91eeead4cf73366d070254f801e423"],"Storm":["Wow28/StormInsight","51d1c87292de08db13ae8d166e0f906d5ac2246b"]}
PANELS = tuple(REPOS)
GAPS = (14,4)
NATURAL = PANELS[:3]
GROUPS = dict(Pulse=200,Ferro=300,Dendrite=100,Storm=128)
END = dict(Pulse=(16,48,80,112,144),Ferro=(12,50,150,350),
           Dendrite=(16,40,64,88),Storm=(12,24,36))
CENTER = dict(Pulse=(32,64,96),Ferro=(22,32,42),Dendrite=(22,32,42),Storm=(96,192,288))
STORM = "USA/vil/2019/SEVIR_VIL_STORMEVENTS_2019_0701_1231.h5"
DENDRITE = "Dendrite_growth/Dendrite_growth_test_10_90.npy"
ROOT="reserve65a"
SPLIT="split65a"
H63="53bf72066bdad6269a12096d14b450585d68b67b26e12fcad9381564260bd4f0"


def fetch(url,size=None,part=None,expected=None):
    for attempt in range(12):
        host=("hf-mirror.com","huggingface.co")[attempt%2]
        headers={"Accept-Encoding":"identity"}
        if part:
            lo,n=part
            assert 0<n<=9_000_000 and 0<=lo<=size-n
            headers["Range"]=f"bytes={lo}-{lo+n-1}"
        try:
            with requests.get("https://"+host+url,headers=headers,timeout=(8,60),stream=True) as r:
                r.raise_for_status()
                assert r.url.startswith("https://")
                if size is None:
                    return r.json()
                if part:
                    assert r.status_code==206
                    assert r.headers["Content-Range"]==f"bytes {lo}-{lo+n-1}/{size}"
                    payload=r.raw.read(n+1)
                    assert len(payload)==n
                else:
                    assert r.status_code==200
                    payload=r.raw.read(size+1)
                    assert len(payload)==size
                    assert expected is not None and ar.sha(payload)==expected
                return payload
        except Exception as e:
            if attempt>=11:raise RuntimeError((url.split('/')[-1],part,type(e).__name__))from None
            time.sleep(1+attempt)
    raise AssertionError


def inventory(root):
    def query(p):
        repo,commit=REPOS[p]
        dst=root/"source"/(p+".json")
        if not dst.exists():
            data=fetch("/api/datasets/"+repo+"/revision/"+commit+"?blobs=true")
            assert data["sha"]==commit
            records=[]
            for d in sorted(data["siblings"],key=lambda r:r["rfilename"]):
                x=d["rfilename"]
                if ((p=="Pulse" and x.startswith("data/test/") and x.endswith(".hdf5"))or
                    (p=="Ferro" and x.startswith("d2/data/")and x.endswith(".npy"))or
                    (p=="Dendrite" and x==DENDRITE)or(p=="Storm"and x==STORM)):
                    assert d["size"]==d["lfs"]["size"] and len(d["lfs"]["sha256"])==64
                    records.append(dict(url="/datasets/"+repo+"/resolve/"+commit+"/"+x,
                           size=d["size"],sha=d["lfs"]["sha256"]))
            assert len(records)==(GROUPS[p]if p in ("Ferro","Pulse")else 1)
            ar.put(dst,records)
        return ar.get(dst)
    with ThreadPoolExecutor(max_workers=4)as pool:
        return dict(zip(PANELS,pool.map(query,PANELS)))


def get_files(home):
    root=home/ROOT
    d=inventory(root)
    print("inventory",[(p,len(d[p]))for p in PANELS])
    for p in ("Dendrite","Storm"):
        doc=d[p][0]
        f=root/"source"/(p+".npy" if p=="Dendrite" else "Storm.id")
        if not f.exists():
            if p=="Dendrite":
                # Use small parallel ranges, then check LFS at file level.
                parts=[(i,min(2**21,doc["size"]-i))for i in range(0,doc["size"],2**21)]
                with ThreadPoolExecutor(6)as pool:
                    buf=b"".join(pool.map(lambda pair:fetch(doc["url"],doc["size"],pair),parts))
                assert ar.sha(buf)==doc["sha"]
            else:
                assert doc["size"]==3908920610
                head=fetch(doc["url"],doc["size"],(0,2048))
                # Offsets pre-checked with h5py against the pinned, contiguous archive.
                assert head.startswith(b"\x89HDF")
                ar.write(root/"source"/"Storm.head",head)
                buf=fetch(doc["url"],doc["size"],(3908915200,5410))
            ar.write(f,buf)
        if p=="Storm":
            q=np.frombuffer(f.read_bytes(),dtype="|S10")[:128]
            assert len(set(q))==128
        else:
            assert ar.stamp(f)==doc["sha"] and np.load(f,mmap_mode="r").shape==(100,100,64,64)
        print("verified",p,ar.stamp(f),flush=True)
    ar.put(root/"source"/"catalog.json",d)
    print("ready",ar.stamp(root/"source"/"catalog.json"),flush=True)


def array(root,p,i,src):
    url,size=src["url"],src["size"]
    ends=END[p]
    traces=[]
    def grab(pos,n):
        v=fetch(url,size,(pos,n))
        traces.append(dict(offset=pos,count=n,sha=ar.sha(v)))
        return v
    ident=None
    if p=="Pulse":
        v=fetch(url,size,expected=src["sha"])
        with h5py.File(io.BytesIO(v),"r")as h:
            field=h["t0_fields/voltage"]
            assert field.shape==(1,161,128,128)and field.dtype==np.dtype("f")
            x=field[0]
            out=[x[k-4:k+1] for k in ends]
    elif p=="Dendrite":
        arr=np.load(root/"source"/"Dendrite.npy",mmap_mode="r",allow_pickle=False)
        assert arr.shape==(100,100,64,64) and arr.dtype==np.dtype("<f2")
        out=[arr[i,k-4:k+1] for k in ends]
    elif p=="Ferro":
        assert size==65699968
        f=io.BytesIO(grab(0,128))
        assert np.lib.format.read_magic(f)==(1,0)
        shape,order,dtype=np.lib.format.read_array_header_1_0(f)
        assert shape==(401,10,64,64)and not order and dtype==np.dtype("<f4")and f.tell()==128
        frame=10*64*64*4
        out=[np.frombuffer(grab(128+frame*(k-4),5*frame),dtype=dtype).reshape(5,10,64,64)[:,5]for k in ends]
    else:
        assert p=="Storm"
        size_evt=384*384*49
        v=grab(2048+size_evt*i,size_evt)
        event=np.frombuffer(v,"u1").reshape(384,384,49).transpose(2,0,1)
        out=[event[k-4:k+1] for k in ends]
        ident=np.frombuffer((root/"source"/"Storm.id").read_bytes(),dtype="|S10")[i].decode("ascii")
    return np.stack(out).astype("<f4"),traces,ident


def extract(v,p,i):
    assert np.isfinite(v).all()
    xy=np.array(CORE)
    sta=np.stack([design(g) for g in GAPS])
    # Use all masks to make the missing-value rule independent of the policy.
    out=[]
    for ti,k in enumerate(END[p]):
        block=v[ti]
        for u in CENTER[p]:
            for w in CENTER[p]:
                assert u>=18 and u+18<=block.shape[1]and w>=18 and w+18<=block.shape[2]
                x=block[sta[...,2]+4,sta[...,0]+u,sta[...,1]+w]
                z=block[-2:,xy[:,0]+u,xy[:,1]+w]
                if p=="Storm" and ((x==255).any()or(z==255).any()):continue
                assert x.shape==(2,6,75) and np.all(x[:,:,:27]==x[:,:1,:27])
                y=z[1].astype("d")-z[0].astype("d")
                out.append(dict(x=x,y=y,cluster=i,time=k,first=u,second=w))
    if not out:
        assert p=="Storm"
        return {k:np.empty(s,t)for k,s,t in (
            ("x",(0,2,6,75),"f"),("y",(0,16),"d"),("cluster",(0,),"i8"),
            ("time",(0,),"i8"),("first",(0,),"i8"),("second",(0,),"i8"))}
    return {k:np.stack([r[k]for r in out])for k in out[0]}


def store(root,q):
    p,i,src=q
    dst=root/"samples"/f"{p}{i:03d}.npz"
    path=dst.with_suffix(".json")
    if not path.exists():
        v,trace,ident=array(root,p,i,src)
        out=extract(v,p,i)
        sha=ar.pack(dst,**out)
        ar.put(path,dict(archive=src,panel=p,index=i,shape=v.shape,digest=ar.sha(v.tobytes()),ranges=trace,
                         identifier=ident,kept=len(out["y"]),sha=sha))
    existing=ar.get(path)
    assert existing["archive"]==src and existing["panel"]==p and existing["index"]==i
    assert existing["sha"]==ar.stamp(dst)
    return p,i


def seal(home):
    root=home/ROOT
    ref=home/"split63a"/"manifest.json"
    assert ar.stamp(ref)==H63
    old=home/"split62a"/"manifest.json"
    assert ar.stamp(old)==ar.get(ref)["previous"]
    seen={r["digest"]for j in (old,ref) for d in ar.get(j)["panels"].values()
          for block in d["records"]for r in block}
    assert len(seen)==1954
    reg={}
    src=ar.get(root/"source"/"catalog.json")
    for p in PANELS:
        rows=[]
        audit=[]
        for i in range(GROUPS[p]):
            f=root/"samples"/f"{p}{i:03d}.npz"
            d=ar.get(f.with_suffix(".json"))
            assert d["archive"]==src[p][i%len(src[p])]
            assert d["index"]==i and d["panel"]==p
            if d["digest"]in seen:
                # Storm events 56 and 115 have no admissible windows.
                # This exception cannot remove or admit a scored row.
                assert (p,i,d["kept"])==("Storm",115,0)
                assert d["identifier"]=="S848291"and audit[56]["identifier"]=="S854773"
                assert d["digest"]==audit[56]["digest"] and audit[56]["kept"]==0
                assert d["ranges"][0]["offset"]!=audit[56]["ranges"][0]["offset"]
            seen.add(d["digest"])
            audit.append(d)
            rows.append(ar.load(f,d["sha"]))
        data={k:np.concatenate([r[k] for r in rows])for k in rows[0]}
        x=data.pop("x")
        count=len(x)
        assert count==sum(a["kept"]for a in audit)
        assert np.array_equal(data["cluster"],np.repeat(np.arange(GROUPS[p]),[a["kept"]for a in audit]))
        total=GROUPS[p]*len(END[p])*9
        assert len(data["y"])==count and 0<count<=total
        assert count==total or p=="Storm"
        assert np.isfinite(x).all()and np.isfinite(data["y"]).all()
        hp=ar.pack(home/"pilot65a"/(p+".npz"),v=x[:,:,0,:27])
        hx=ar.pack(home/"extra65a"/(p+".npz"),v=x[:,:,:,27:])
        hy=ar.pack(home/"answer65a"/(p+".npz"),**data)
        f=home/SPLIT/(p+".json")
        ar.put(f,audit)
        reg[p]=dict(groups=GROUPS[p],count=count,removed=total-count,origin=ar.stamp(f),
          pilot=hp,extra=hx,answer=hy,digests=[a["digest"]for a in audit],
          members=[a["kept"]for a in audit])
        print("panel",p,count,total-count,sum(d["kept"]==0 for d in audit),flush=True)
    out=home/SPLIT/"manifest.json"
    ar.put(out,dict(panels=reg,gaps=GAPS,previous=H63,files=ar.stamp(root/"source"/"catalog.json")))
    print("register",ar.stamp(out),flush=True)


def run(home,dest,slot):
    root=home/ROOT
    catalog=root/"source"/"catalog.json"
    if slot==0:get_files(home)
    for _ in range(1200):
        if catalog.exists():break
        time.sleep(2)
    src=ar.get(catalog)
    jobs=[(p,i,src[p][i%len(src[p])])for i in range(slot,300,8)for p in PANELS if i<GROUPS[p]]
    with ThreadPoolExecutor(max_workers=4)as pool:
        done=[pool.submit(store,root,q)for q in jobs]
        failed=[]
        for f in as_completed(done):
            try:print("complete",*f.result(),flush=True)
            except Exception as e:
                failed.append(f)
                print("failed",jobs[done.index(f)][:2],type(e).__name__,str(e)[:80],flush=True)
        if failed:failed[0].result()
    ar.put(dest/f"complete{slot}.json",dict(slot=slot,count=len(jobs)))
    if slot==0:
        for _ in range(3200):
            if all((dest/f"complete{j}.json").exists()for j in range(8)):break
            time.sleep(3)
        else:raise TimeoutError
        seal(home)
    print("end",slot,flush=True)


if __name__=="__main__":
    d,j,h=sys.argv[1:]
    if d=="seal":seal(Path(h))
    else:run(Path(h),Path(d),int(j))
