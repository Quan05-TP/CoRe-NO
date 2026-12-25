"""Independent horizontal convection diagnostic. See RESERVE.md."""
import io
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from inverse29.sampling import deposit,uniform,saved
from observatory.h15.ranges import request,sha,write

LEVELS=("0.2","0.5","1.0")
STARTS=tuple(range(490,981,70))
SIZE=4194304128
STEP=512*512*8


def address(h):
    return f"https://zenodo.org/api/records/8288788/files/v_b_{h}_interp512x512_nt1000.npy/content"


def check(h):
    b=request(address(h),0,128,SIZE)[0]
    f=io.BytesIO(b)
    assert np.lib.format.read_magic(f)==(1,0)
    shp,order,dtype=np.lib.format.read_array_header_1_0(f)
    assert f.tell()==128 and shp==(2,1000,512,512) and not order and dtype.str=="<f8"
    return sha(b)


def key(h,t):
    return f"Height{h.replace('.','')}_{t}"


def tiles(fields):
    assert fields.shape==(7,512,512)
    for i in range(4):
        for j in range(4):
            for w in (128,64):
                x=128*i+64-w//2
                y=128*j+64-w//2
                q=uniform(w)
                yield f"{i}_{j}_{w}",q@fields[:,x:x+w,y:y+w]@q.T


def one(task):
    folder,h,start,digest=task
    k=key(h,start)
    if saved(folder,k):return
    url=address(h)
    parts=[]
    extents=[]
    for dt,n in ((0,3),(3,2),(5,2)):
        offset=128+(1000+start+dt)*STEP
        b=request(url,offset,n*STEP,SIZE)[0]
        parts.append(np.frombuffer(b,"<f8").reshape(n,512,512))
        extents.append([offset,len(b),sha(b)])
    values=np.concatenate(parts)
    assert np.isfinite(values).all()
    ids,fields=zip(*tiles(values))
    assert len(ids)==32
    deposit(folder,k,np.stack(fields),[k+"_"+v for v in ids],
            np.tile(np.arange(start,start+7),(32,1)),height=h,start=start,header=digest,
            source=url,extents=extents,channel=1,group="CBL")
    print(k,"32 sealed",flush=True)


def run(folder,workers=2):
    headers={h:check(h)for h in LEVELS}
    jobs=[(folder,h,j,headers[h])for h in LEVELS for j in STARTS]
    assert len(jobs)==24
    with ThreadPoolExecutor(workers)as pool:list(pool.map(one,jobs))
    for _,h,j,d in jobs:assert saved(folder,key(h,j))
    print("completed",len(jobs)*32,flush=True)
