"""Produce dense training packets without reading the test split.

Two temporal lengths, four physical symmetries, four signed exposures.
All reflections at training use native values under the reflected mask.
"""
from pathlib import Path
import numpy as np
import sys,time,json
from . import age_augment as U
A,R=U.A,U.A.R
Q,B=R.Q,R.B
IDS=((0,0),(1,0),(0,1),(1,1))
LAGS=(3,7)


def batch(v,mode):
    # Source shape [m,4,time,20,20]. Use independent packets per
    # distance and orientation while keeping each group intact.
    n=len(v)
    idx=np.indices((n,2,4,2)).reshape(4,-1).T
    i,t,k,w=idx.T
    f,r=np.array(IDS)[k].T
    jobs=np.stack([i,w,U.D.INJECT+np.array(LAGS)[t],i*0,f,r],1)
    x,y=Q.read(v,mode,jobs)
    return np.column_stack([x,y]).reshape(n,2,4,4,235)


def cache(root,mode,n):
    return root/U.LABEL/(mode+str(n)+".npy")


def create(root,n):
    U.seal(root,n)
    top=root/U.LABEL
    src=top/f"receipt{n}.json"
    rows=json.loads(src.read_bytes())
    out=[]
    if len(rows)!=n:
        raise ValueError("count")
    for mode in B.MODES:
        f=cache(root,mode,n)
        if not f.exists():
            tmp=f.with_suffix(".tmp.npy")
            data=np.lib.format.open_memmap(tmp,mode="w+",shape=(n,2,4,4,235),dtype="f4")
            for j in range(0,n,32):
                frames=[]
                for k in range(j,j+32):
                    v,row=U.item(root,k)
                    if rows[k]!=row:
                        raise ValueError("simulation changed")
                    frames.append(v)
                data[j:j+32]=batch(np.stack(frames),mode)
            data.flush()
            del data
            tmp.replace(f)
        v=np.load(f,mmap_mode="r",allow_pickle=False)
        for j in range(0,n,128):
            if not np.isfinite(v[j:j+128]).all():
                raise ValueError("bad read")
        out.append([mode,R.digest(f)])
    receipt=[R.digest(src),out]
    path=top/f"ready{n}.json"
    if path.exists() and json.loads(path.read_bytes())!=receipt:
        raise ValueError("cache changed")
    path.write_bytes((json.dumps(receipt,indent=1)+"\n").encode())
    print("ready",n,R.digest(path),receipt,flush=True)


def get(root,n,mode,pin=None):
    f=cache(root,mode,n)
    path=f.parent/f"ready{n}.json"
    if pin and R.digest(path)!=pin:
        raise ValueError("input lock")
    d,rows=json.loads(path.read_bytes())
    if R.digest(f)!=dict(rows)[mode]or R.digest(f.parent/f"receipt{n}.json")!=d:
        raise ValueError("changed source")
    a=np.load(f,mmap_mode="r",allow_pickle=False)
    if a.shape!=(n,2,4,4,235)or a.dtype.str!="<f4":
        raise ValueError("calibration")
    return a


if __name__=="__main__":
    create(Path(sys.argv[1]),int(sys.argv[2]))
