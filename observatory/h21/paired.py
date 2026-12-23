"""Shared start, two Ra values. Non-overlapping time windows are dependent."""
import sys
from pathlib import Path
import numpy as np
from ..h15.ranges import write,npfile,sha
from . import cache,damped

CASES=("rb12","rb20")
CUTS=np.arange(12,498,15)
N=2*len(CUTS)

def order():return np.random.default_rng(24769).permutation(N)

def collect(root,blind):
    initial=set()
    obs=[]
    entries=[]
    for key in CASES:
        f=root/"raw"/(key+".npz")
        cache.check(f,key)
        with np.load(f)as a:
            v=a["temp"]
            it=a["time"]
        if len(v)!=500+int(key=="rb20")or v.shape[1:]!=(128,128):
            raise ValueError("shape")
        if not np.allclose(np.diff(it),2.e-5,atol=2.e-12):raise ValueError("clock")
        if (v[:,0]!=1.).any()or (v[:,-1]!=0.).any():raise ValueError("plates")
        start=sha(v[0].tobytes())
        initial.add(start)
        v=v.transpose(0,2,1)
        for t in CUTS:
            x,y=damped.measure(v,t)
            f=root/"Paired"/"reference"/(str(len(obs))+".npz")
            npfile(f,delta=y)
            entries.append(dict(key=key,frame=int(t),time=float(it[t]),initial=start,
                index=len(obs),input=sha(x.tobytes()),response=sha(f.read_bytes())))
            obs.append(x)
    if len(initial)!=1:raise ValueError("different starts")
    x=np.vstack(obs)[order()]
    if len(np.unique(x[:,:16],axis=0))!=N or (np.ptp(x[:,:16],axis=1)==0).any():
        raise ValueError("pilot")
    path=root/"Paired"/"cohort.json"
    write(path,dict(n=N,entries=entries,sources=[cache.RESOURCES[k]for k in CASES]))
    npfile(blind/"table.npz",x=x)
    write(blind/"blind.json",dict(cohort=sha(path.read_bytes()),table=sha((blind/"table.npz").read_bytes()),n=N))
    print(N,sha(path.read_bytes()),sha((blind/"blind.json").read_bytes()),
          sha((blind/"table.npz").read_bytes()),start)

if __name__=="__main__":collect(Path(sys.argv[1]),Path(sys.argv[2]))
