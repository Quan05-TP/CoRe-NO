"""Second independent acquisition. Never import a fitted reader or policy."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import itertools
import sys
import time
import numpy as np
import h5py
import requests
from .data import ar, merge, design, CORE
from .volume import GAP, Public

REPOS = {
    "Helm": ("polymathic-ai/helmholtz_staircase","a24295051ca7ff772b08c9e1645d965b057c6298"),
    "Pool": ("hpcforge/BubbleML_2","262b6556bba330187bae0dfbd6f04e0622c3c853"),
    "Curved": ("camlab-ethz/CE-CRP","656754abfa7abd7d9e1e8f4599aa89ebe38d9fca"),
    "Vortex": ("camlab-ethz/NS-SVS","ac9ffc209b65283307bea5c4675d405710c43454"),
    "Merger": ("polymathic-ai/post_neutron_star_merger","721253cd3220d158d3088c0cce4558dd444d1353")
}
BOIL = dict(Saturated="PoolBoiling-Saturated-FC72-2D",Subcooled="PoolBoiling-Subcooled-LN2-2D",
            Flow="FlowBoiling-VelScale-FC72-2D")
PLANE = dict(Curved=("data",715,5),Vortex=("velocity",1177,3))
UNITS = dict(Helm=16,Saturated=20,Subcooled=20,Flow=15,Curved=128,Vortex=128,Merger=8)
PANELS = tuple(UNITS)
STUDY = "flow63a"
ORIGIN = "split63a"
MULT = dict(Helm=128,Saturated=84,Subcooled=84,Flow=80,Curved=24,Vortex=24,Merger=120)


def inventory(root):
    def fetch(key):
        repo,h = REPOS[key]
        meta = root/"headers"/(key+".json")
        if not meta.exists():
            for k in range(10):
                try:
                    base = ("hf-mirror.com","huggingface.co")[k%2]
                    r = requests.get("https://"+base+"/api/datasets/"+repo,timeout=(6,20))
                    r.raise_for_status()
                    d = r.json()
                    assert d["sha"] == h
                    paths = sorted(t["rfilename"] for t in d["siblings"]
                                   if t["rfilename"].endswith((".nc",".hdf5")))
                    ar.put(meta,dict(paths=paths,repo=repo,revision=h))
                    break
                except (OSError,ValueError,AssertionError):
                    if k==9:raise
                    time.sleep(2+k)
        data = ar.get(meta)
        assert (data["repo"],data["revision"]) == (repo,h)
        data = data["paths"]
        def urls(paths):return [repo+"/resolve/"+h+"/"+f for f in paths]
        if key == "Helm":return {key:urls([p for p in data if "/test/" in p])}
        if key == "Merger":return {key:urls(data)}
        if key in PLANE:
            n = PLANE[key][0]+"_0.nc"
            assert n in data
            return {key:urls([n])*128}
        return {k:urls([f for f in data if f.startswith(name+"/")]) for k,name in BOIL.items()}
    with ThreadPoolExecutor(4) as pool:
        listed = dict(t for x in pool.map(fetch,REPOS) for t in x.items())
    assert {k:len(v) for k,v in listed.items()} == UNITS
    return listed


def layout(p):
    if p=="Helm":
        return [(1,range(64,1024,128),(48,112,192)),(2,(128,384,640,896),(128,)),
                (5,(128,384,640,896),(128,))]
    if p=="Flow":
        cuts = (128,384,672,960,1216)
        return [(1,(24,64,112),cuts),(3,(80,),cuts)]
    if p in BOIL:
        return [(1,(32,80,160,256),(64,192,320,448)),(3,(80,256),(128,384)),(7,(256,),(256,))]
    if p in PLANE:
        return [(1,(32,96),(32,96)),(2,(64,),(64,)),(3,(64,),(64,))]
    assert p=="Merger"
    return [(1,(32,96,160),(32,64,96)),(3,(96,),(64,))]


def emit(a,p,i,r,e,j):
    assert a.ndim==3 and len(a)==6
    z = design(GAP)
    for t in range(2):
        for pitch,rows,cols in layout(p):
            points = np.array(list(itertools.product(rows,cols)))
            pos = points[:,None,None,:]+pitch*z[None,:,:,:2]
            loc = points[:,None]+pitch*np.asarray(CORE)[None]
            assert pos.min()>=0 and np.all(pos.max((0,1,2))<a.shape[1:])
            x = a[t+4+z[None,:,:,2],pos[...,0],pos[...,1]]
            y = a[t+4,loc[...,0],loc[...,1]]-a[t+3,loc[...,0],loc[...,1]]
            assert x.shape==(len(points),6,75) and y.shape==(len(points),16)
            assert (x[:,:,:27]==x[:,:1,:27]).all()
            def ids(k):return np.full(len(x),k,"i2")
            yield dict(x=x,y=y,era=ids(e),pitch=ids(pitch),cluster=ids(i),slice=ids(j),
                       row=ids(r),window=ids(t),site=points.astype("i2"))


def blocks(src,p,i):
    rows,stamps = [],[]
    with h5py.File(src,"r") as h:
        if p in PLANE:
            name,n,c = PLANE[p]
            d = h[name]
            assert d.shape==(n,21,c,128,128) and d.chunks==(1,1,c,128,128)
            indices,times = (n-128+i,),(4,10)
        else:
            if p=="Helm":
                d = h["t0_fields/pressure_re"]
                assert d.ndim==4 and d.shape[1:]==(50,1024,256)
                indices,times = range(d.shape[0]),(7,29)
            elif p=="Merger":
                d = h["t0_fields/density"]
                assert d.shape[1:]==(181,192,128,66)
                indices,times = range(d.shape[0]),(36,90)
            else:
                d = h["temperature"]
                assert d.ndim==3 and d.shape[1:]==((160,1344)if p=="Flow" else (512,512))
                indices,times = (None,),(d.shape[0]//3,2*d.shape[0]//3)
            assert d.chunks is None and d.id.get_offset() is not None
        assert d.compression is None and d.dtype.str=="<f4"
        for r in indices:
            for e,t in enumerate(times):
                a = d[r,t:t+6,0,:,:] if p in PLANE else src.read_frames(d,r,t,6)
                assert len(a)==6 and np.isfinite(a).all()
                k = 0 if r is None else r
                stamps.append(dict(row=k,time=t,digest=ar.sha(a.tobytes())))
                if p=="Merger":
                    for j in (20,32,44):rows.extend(emit(a[:,:,:,j],p,i,k,e,j))
                else:
                    rows.extend(emit(a,p,i,k,e,-1))
        return merge(rows),stamps,d.shape


def unit(root,p,i,url):
    f = root/"raw"/f"{p}{i:03d}.npz"
    path = f.with_suffix(".json")
    if not path.is_file():
        src = Public(root,p,i,url)
        if p in PLANE:src.shared = root/"index"/p
        a,labels,shape = blocks(src,p,i)
        assert len(a["x"])==MULT[p]*len(labels)//2
        sha = ar.pack(f,**a)
        ar.put(path,dict(p=p,index=i,url=url,shape=shape,size=src.size,chunks=src.chunks,
                         records=labels,sha=sha))
    info = ar.get(path)
    assert (info["p"],info["index"],info["url"])==(p,i,url)
    assert ar.stamp(f)==info["sha"]


def retry(root,p,i,url):
    for j in range(3):
        try:
            unit(root,p,i,url)
            return
        except (OSError,RuntimeError) as ex:
            print("retry",p,i,j,type(ex).__name__,flush=True)
            if j==2:raise
            time.sleep(4+j)



def seal(home):
    root = home/STUDY
    targets = inventory(root)
    h = home/"split62a"/"manifest.json"
    previous = ar.stamp(h)
    assert previous=="861d4e38c0bf5b5a01b956d4411aa06ea9208279f31608139308adb594a1a9c5"
    seen = {m["digest"]:("flows",j,m["row"],m["time"])
            for p in ar.get(h)["panels"].values()
            for j,b in enumerate(p["records"]) for m in b}
    assert len(seen)==1220
    reg,duplicates = {},[]
    for p in PANELS:
        proof,allrows = [],[]
        for i,url in enumerate(targets[p]):
            f = root/"raw"/f"{p}{i:03d}.npz"
            d = ar.get(f.with_suffix(".json"))
            assert d["url"]==url and d["index"]==i and d["p"]==p
            for r in d["records"]:
                t = (p,i,r["row"],r["time"])
                k = r["digest"]
                if k in seen:duplicates.append((seen[k],t))
                seen[k] = t
            proof.append(d)
            allrows.append(ar.load(f,d["sha"]))
        data = merge(allrows)
        x = data.pop("x")
        assert x.shape==(len(data["y"]),6,75) and (x[:,:,:27]==x[:,:1,:27]).all()
        assert np.array_equal(np.unique(data["cluster"]),np.arange(UNITS[p]))
        hp = ar.pack(home/"pilot63a"/(p+".npz"),v=x[:,0,:27])
        hx = ar.pack(home/"extra63a"/(p+".npz"),v=x[:,:,27:])
        hy = ar.pack(home/"answer63a"/(p+".npz"),**data)
        path = home/ORIGIN/(p+".json")
        ar.put(path,proof)
        reg[p] = dict(groups=UNITS[p],count=len(x),rows=sum(len(d["records"])for d in proof)//2,
                 pilot=hp,extra=hx,answer=hy,origin=ar.stamp(path),
                 records=[q["records"]for q in proof])
        print("panel",p,UNITS[p],reg[p]["rows"],len(x),flush=True)
    file = home/ORIGIN/"manifest.json"
    ar.put(file,dict(panels=reg,duplicates=duplicates,gap=GAP,previous=previous))
    print("register",ar.stamp(file),"distinct",len(seen)-1220,"collisions",len(duplicates),flush=True)


def collect(home,dest,slot):
    root = home/STUDY
    urls = inventory(root)
    jobs = []
    for at in range(slot,128,8):
        for p in ("Merger","Curved","Vortex","Helm","Flow","Saturated","Subcooled"):
            if at<UNITS[p]:jobs.append((p,at))
    with ProcessPoolExecutor(4) as pool:
        calls = {pool.submit(retry,root,p,i,urls[p][i]):(p,i) for p,i in jobs}
        errors = []
        for f in as_completed(calls):
            try:
                f.result()
                print("complete",*calls[f],flush=True)
            except Exception as ex:
                errors.append(f)
                print("failed",*calls[f],type(ex).__name__,str(ex)[:82],flush=True)
        if errors:errors[0].result()
    ar.put(dest/f"done{slot}.json",dict(slot=slot,jobs=jobs))
    if slot==0:
        for j in range(3200):
            if all((dest/f"done{i}.json").is_file() for i in range(8)):break
            time.sleep(4)
        else:raise TimeoutError("other downloads")
        seal(home)
    print("end",slot,flush=True)


if __name__=="__main__":
    dest,slot,home=sys.argv[1:]
    if dest=="seal":seal(Path(home))
    elif dest=="inventory":print({p:len(v) for p,v in inventory(Path(home)/STUDY).items()},flush=True)
    else:collect(Path(home),Path(dest),int(slot))
