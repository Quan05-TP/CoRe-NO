"""Range collection with a split between measured candidates and responses."""
import concurrent.futures as cf
import numpy as np
import os,time,json
from pathlib import Path
from hashlib import sha256
from pulse38 import acoustic as A
from pulse38.temperature import reduce_cells
from trial42 import remote as R,protocol as P
from . import reserve as V,laboratory as L


PIN="f9f292436b02008c7ec05604d7fe3f0d25e643b958c00fa143ac38aaa898ea6a"
DIRECT=Path(__file__).with_name("reserve.json")


def list_cases():
    assert P.blob(DIRECT)==PIN
    spec=json.loads(DIRECT.read_bytes())
    assert spec["revision"]==P.REVISION
    assert spec["prior"]==R.DIGEST
    for k,source in enumerate(V.PANELS):
        for n,(track,meta)in enumerate(sorted(spec["tasks"][source].items())):
            yield f"obs{k}_{n:03}",dict(panel=source,track=track,meta=meta,starts=spec["starts"])
    for i in spec["wave"]["sources"]:
        for z in spec["wave"]["planes"]:
            yield f"air{i}_{z:02}",dict(panel="air",track=f"{i}_{z}",i=i,z=z)


def save(path,arr):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb")as fp:np.save(fp,arr,allow_pickle=False)
    h=P.blob(tmp)
    if path.exists():assert P.blob(path)==h
    os.replace(tmp,path)
    return h


def flow(spec,xyz):
    meta=spec["meta"]
    t,h,w=meta["shape"]
    src=P.URL+meta["shard"]
    i,j,u=xyz.T
    logs=[]
    obs=[]
    names=[]
    for s in spec["starts"]:
        a=meta["byte"]+s*h*w*4
        b=a+25*h*w*4
        assert s+25<=t
        arr,length=R.acquire(src,a,b)
        assert length==meta["length"]
        y=np.frombuffer(arr,dtype="<f4").reshape(25,h,w)
        assert np.isfinite(y).all()
        logs.append([a,b-a,sha256(arr).hexdigest()])
        for step in P.CLOCKS:
            for width,r,k in P.views(h,w):
                v=reduce_cells(y[::step,r:r+width,k:k+width].astype(float)[:7],width)
                obs.append(v[u+4,i,j])
                names.append([s,step,width,r,k])
    assert len(names)==180
    return np.stack(obs),names,logs


def pressure(spec,xyz):
    src=A.MESH.format(spec["i"])
    y,logs=A.plane(src,spec["z"],1)
    c=A.firwin(17,2800,fs=16000,window="hann")
    i,j,u=xyz.T
    obs=[]
    names=[]
    for x0,y0 in A.ORIGINS:
        for step in A.STRIDES:
            r=A.CUTS[:,None]+step*u
            p=y[y0+j[None,:,None],x0+i[None,:,None],r[...,None]-np.arange(17)]
            obs.append((p@c).astype(np.float32))
            names.extend([[int(s),step,20,x0,y0]for s in A.CUTS])
    assert len(names)==480
    return np.concatenate(obs),names,logs


def paths(folder,code):
    return [folder/t/(code+ext)for t,ext in (("report",".npy"),("sealed",".npy"),("manifest",".json"))]


def check(folder,code,spec):
    vis,out,header=paths(folder,code)
    h=json.loads(header.read_bytes())
    assert h["spec"]==spec and h["schedule"]==PIN
    assert P.blob(vis)==h["report"] and P.blob(out)==h["sealed"]
    return {"code":code,"header":P.blob(header),"report":h["report"],"sealed":h["sealed"]}


def one(folder,code,spec,xyz):
    vis,out,header=paths(folder,code)
    if not header.is_file():
        fn=pressure if spec["panel"]=="air"else flow
        v,names,logs=fn(spec,xyz)
        assert v.shape==(len(names),387)and np.isfinite(v).all()
        x=v[:,:355].astype("<f4")
        y=(v[:,355:371]-v[:,371:]).astype("<f4")
        a=save(vis,x)
        b=save(out,y)
        d=dict(schedule=PIN,spec=spec,labels=names,reads=logs,report=a,sealed=b)
        tmp=header.with_suffix(".tmp")
        tmp.write_bytes((json.dumps(d,sort_keys=True)+"\n").encode())
        os.replace(tmp,header)
    return check(folder,code,spec)


def collect(folder,workers=3):
    for child in ("report","sealed","manifest"):
        (folder/child).mkdir(parents=True,exist_ok=True)
    cases=list(list_cases())
    assert len(cases)==156
    xyz=L.geometry(L.rolls.Layer(13000.,.005,"cpu")).numpy()
    start=time.monotonic()
    errors=[]
    with cf.ThreadPoolExecutor(workers)as pool:
        todo={pool.submit(one,folder,c,s,xyz):c for c,s in cases}
        for j,f in enumerate(cf.as_completed(todo),1):
            try:f.result()
            except Exception as e:
                print("fault",todo[f],type(e).__name__,str(e)[:130],flush=True)
                errors.append(todo[f])
            if j%10==0 or j==len(todo):print(j,len(todo),len(errors),round(time.monotonic()-start,2),flush=True)
    if errors:raise RuntimeError(errors)
    summary=[check(folder,c,s)for c,s in cases]
    raw=(json.dumps(summary,sort_keys=True,indent=1)+"\n").encode()
    p=DIRECT.with_name("instruments.json")
    if p.exists():assert p.read_bytes()==raw
    else:p.write_bytes(raw)
    print("locked",P.blob(p),flush=True)
