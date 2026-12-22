"""Public Dedalus variable-heating archive. Isolate labels at the curator.

Read only scalar and clock pages. Never interpolate across the observation
cutoff. For the Chebyshev vertical grid clip a point's quadrature footprint
to its own side of the blind boundary before spatial averaging.
"""
import io,json,sys,struct,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import requests
from observatory.h15.ranges import request,read,sha,npfile,write

REV="5ad3044ec6c272410b3ed868a2699dcc91bf17e0"
REPO="ajthor/rayleigh-benard-pi-dedalus"
BASE="https://huggingface.co/datasets/"+REPO+"/resolve/"+REV+"/"
TAIL=65536
def inventory(root):
    f=root/"index"/"dedalus.json"
    if f.exists():return json.loads(f.read_bytes())
    r=requests.get("https://huggingface.co/api/datasets/"+REPO+"/tree/"+REV,params={"recursive":"true"},timeout=24)
    r.raise_for_status()
    d={e["path"]:e["size"]for e in r.json()if e["path"].endswith(".parquet")}
    if len(d)!=240:raise ValueError("archive inventory")
    write(f,d)
    return d

def path(split,i):
    n={"train":200,"test":40}[split]
    if not 0<=i<n:raise ValueError(i)
    return f"data/{split}-{i:05d}-of-{n:05d}.parquet"

def readpart(names,split,i,field=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    name=path(split,i)
    total=names[name]
    url=BASE+name
    tail=request(url,total-TAIL,TAIL,total)[0]
    size=struct.unpack("<I",tail[-8:-4])[0]
    if size>TAIL-8 or tail[-4:]!=b"PAR1":raise ValueError("parquet footer")
    meta=pq.read_metadata(pa.BufferReader(b"PAR1"+tail[-8-size:]))
    if meta.num_rows!=5 or meta.num_row_groups!=1:raise ValueError("group")
    group=meta.row_group(0)
    checks={}
    for j in (0,1,6,7,11,12,15,16,17):
        col=group.column(j)
        lo=col.dictionary_page_offset
        hi=lo+col.total_compressed_size
        checks[j]=(col.path_in_schema.split(".")[0],lo,hi)
    if [v[0]for v in checks.values()]!=["spatial_coordinates","buoyancy_initial",
         "buoyancy_trajectory","pressure_trajectory","time_coordinates",
         "rayleigh_number","bump_center","bump_width","bump_amplitude"]:
        raise ValueError("column identity")
    if checks[11][1]<total-TAIL:raise ValueError("time offset")
    b=bytearray(total)
    b[:4]=b"PAR1"
    b[-TAIL:]=tail
    projections=[11,12,15,16,17]
    if field:
        end=checks[6][2]
        step=1<<21
        for left in range(0,end,step):
            n=min(step,end-left)
            b[left:left+n]=request(url,left,n,total)[0]
        projections+=[0,1,6]
    tbl=pq.ParquetFile(pa.BufferReader(b)).read(columns=[checks[j][0]for j in projections],
                                                    use_threads=False)
    def scalar(row,f):
        return row[f].as_py()
    for j in range(5):
        def arr(key):
            col=tbl[key].chunk(0)[j]
            v=col.values
            if pa.types.is_list(v.type):
                if not np.all(v.value_lengths().to_numpy()==len(v[0])):raise ValueError("ragged")
                return v.flatten().to_numpy().reshape(len(v),-1)
            return v.to_numpy()
        m=np.array([tbl[key].chunk(0)[j].as_py()for key in
                    ("rayleigh_number","bump_center","bump_width","bump_amplitude")])
        t=arr("time_coordinates")
        if not np.all(np.diff(t)>0) or not np.isfinite(t).all():raise ValueError("clock")
        yield m,t,({key:arr(key)for key in ("spatial_coordinates","buoyancy_initial","buoyancy_trajectory")}
                    if field else {}),sha(bytes(tail)),sha(memoryview(b)[:end])if field else None

def meta(root,names,split,i):
    f=root/"index"/split/f"dedalus{i}.json"
    if f.exists():return json.loads(f.read_bytes())
    table=[]
    for m,t,d,tag,_ in readpart(names,split,i):
        table.append(dict(p=m.tolist(),times=t.tolist(),pin=tag))
    write(f,table)
    return table

def stats(root,workers=5):
    names=inventory(root)
    with ThreadPoolExecutor(workers)as pool:
        jobs={pool.submit(meta,root,names,split,i):(split,i)
              for split,n in (("test",40),("train",200))for i in range(n)}
        rows={}
        for j,f in enumerate(as_completed(jobs)):
            rows[jobs[f]]=f.result()
            if j%40==39:print("Archive metadata",j+1,flush=True)
    seen=set()
    for split,n in (("train",200),("test",40)):
        d=[row for i in range(n)for row in rows[split,i]]
        up=set(tuple(r["p"])for r in d)
        print(split,len(up),len(seen&up),np.unique([len(r["times"])for r in d],return_counts=True))
        dt=np.concatenate([np.diff(r["times"])for r in d])
        print("dt quantiles",np.quantile(dt,[0,.1,.5,.9,1.]))
        if seen&up or len(up)!=len(d):raise ValueError("forcing overlap")
        seen.update(up)


def weights(vertices,n=20,wrap=False):
    # Integrals of the nearest-site interpolant. On cell edges that border
    # the blind square, disallow a point on the other side contributing.
    x=np.array(vertices,float)
    if np.any(np.diff(x)<=0)or x.min()<0 or x.max()>=1:raise ValueError("axis")
    left=0. if not wrap else (x[-1]-1+x[0])*.5
    right=1. if not wrap else left+1.
    edge=np.r_[left,(x[:-1]+x[1:])*.5,right]
    i=np.arange(n)[:,None]/n
    def overlap(t):
        return np.maximum(0,np.minimum(i+1/n,edge[1:]+t)-np.maximum(i,edge[:-1]+t))
    a=overlap(0.)
    if wrap:a+=overlap(1.)+overlap(-1.)
    def hole(v):return (v>=.25)&(v<.75)
    a*=hole(i+.5/n)==hole(x[None,:])
    if np.any(a.sum(1)==0):raise ValueError("empty quadrature")
    return a/a.sum(1,keepdims=True)

def project(v,coords):
    x,z=coords.reshape(256,64,2).transpose(2,0,1)
    if not (np.all(x==x[:,:1])and np.all(z==z[:1])):raise ValueError("grid")
    a=weights(x[:,0]/4,wrap=True)
    b=weights(z[0])
    return (a@v.reshape(-1,256,64)@b.T).astype('f4')

def extract(root,names,split,i):
    is_public=split=="train"
    key=f"{split}/therm{i:02d}"
    obs=root/"cache"/(key+".npz")
    label=root/"reference"/(key+".npz")
    ledger=root/"proof"/(key+".json")
    if ledger.exists():
        p=json.loads(ledger.read_bytes())
        if sha(obs.read_bytes())!=p["input"]or sha(label.read_bytes())!=p["response"]:
            raise ValueError("invalid cache")
        return
    cases=meta(root,names,split,i)
    xx=[];yy=[];times=[]
    ic=[];params=[];response=[]
    for j,(m,t,d,tag,pin)in enumerate(readpart(names,split,i,True)):
        if cases[j]!=dict(p=m.tolist(),times=t.tolist(),pin=tag):raise ValueError("metadata")
        p=d["buoyancy_trajectory"]
        if p.shape!=(len(t),16384)or len(t)<29 or not np.isfinite(p).all():raise ValueError("data shape")
        xyz=d["spatial_coordinates"]
        np.testing.assert_array_equal(p[0],d["buoyancy_initial"])
        np.testing.assert_allclose(p[0],1.-xyz[:,1],atol=1.e-10)
        grid=project(p[:29],xyz)
        y=(grid[28,8:12,8:12]-grid[27,8:12,8:12]).reshape(16)
        x=grid[2:27].copy()
        x[:,5:15,5:15]=0.
        xx.append(x)
        yy.append(y)
        times.append(t[2:29])
        ic.append(sha(p[0].tobytes()))
        params.append(sha(m.tobytes()))
        response.append(sha(p[27:29].tobytes()))
    npfile(obs,x=np.stack(xx),t=np.stack(times)[:,:25])
    npfile(label,y=np.stack(yy),t=np.stack(times))
    write(ledger,dict(source=path(split,i),revision=REV,split=split,archive=pin,metadata=tag,
          initial=ic,drivers=params,response_frames=response,
          input=sha(obs.read_bytes()),response=sha(label.read_bytes())))

def fetch(root,split,n,workers):
    names=inventory(root)
    with ThreadPoolExecutor(workers)as pool:
        jobs=[pool.submit(extract,root,names,split,i)for i in range(n)]
        for k,f in enumerate(as_completed(jobs)):
            f.result()
            print(split,k+1,"of",n,flush=True)

if __name__=="__main__":
    root=Path(sys.argv[1])
    if sys.argv[2]=="meta":stats(root)
    else:fetch(root,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
