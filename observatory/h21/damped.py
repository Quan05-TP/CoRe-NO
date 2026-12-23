"""Transfer to unseen pairs of damping and speed on the ZEBRA test archive.

Only channel zero and the saved frame index enter the sparse inverse task.
The second channel and every simulation parameter stay with the curator.
"""
from pathlib import Path
import sys
import h5py
import numpy as np
from ident.panels import coarsen
from ..h15.ranges import sha,write,npfile
from ..h20 import stream as S
from . import cache

N=1200
T=27
PANEL="Damped"

def measure(a,t=T):
    if a.shape[0]<t+3 or t<12 or not np.isfinite(a).all():raise ValueError("trajectory")
    z=coarsen(a[t-12:t+3]).astype("f4")
    y=np.diff(z[-7:,5:15,5:15],axis=0)
    z[:,5:15,5:15]=0
    i,j,k=np.asarray(S.GRID).T
    return z[k+12,i,j],y

def order():
    return np.random.default_rng(128131).permutation(N)

def build(root,blind):
    f=root/"raw"/"damped.h5"
    cache.check(f,"damped")
    ledger=[]
    exterior=[]
    with h5py.File(f,"r")as h:
        d=h["test"]
        z=d["states"]
        if z.shape!=(N,2,64,64,30)or z.dtype!=np.float32:raise ValueError("shape")
        p=np.column_stack((d["c"][:],d["k"][:]))
        rng=d["seed"][:]
        uniq,q,n=np.unique(p,axis=0,return_inverse=True,return_counts=True)
        if not np.array_equal(rng,np.arange(2000000,2000000+N)):raise ValueError("seed")
        if not np.array_equal(np.unique(d["bc"][:]),[b"dirichlet"]):raise ValueError("bc")
        if not np.array_equal(np.unique(d["ic"][:]),[b"gaussian"]):raise ValueError("ic")
        initial=set()
        for j in range(N):
            a=z[j,0].transpose(2,0,1)
            # Zero velocity at t=0 and nonnegative Gaussian displacement.
            if np.any(z[j,1,:,:,0])or a[0].min()<-1.e-6 or np.max(a[0])<=.01:
                raise ValueError("channels")
            key=sha(a[0].tobytes())
            if key in initial:raise ValueError("duplicate initial field")
            initial.add(key)
            x,y=measure(a)
            if not np.isfinite(x).all() or not np.ptp(x[:S.PILOT])>0:raise ValueError("observation")
            target=root/PANEL/"reference"/f"{j}.npz"
            npfile(target,delta=y)
            exterior.append(x)
            ledger.append(dict(index=j,cluster=int(q[j]),seed=int(rng[j]),initial=key,
                               input=sha(x.tobytes()),response=sha(target.read_bytes())))
    ext=np.vstack(exterior)[order()]
    if len(np.unique(ext[:,:S.PILOT],axis=0))!=N:raise ValueError("duplicate exterior")
    manifest=root/PANEL/"cohort.json"
    write(manifest,dict(source=cache.RESOURCES["damped"],frame=T,n=N,entries=ledger,
          groups=uniq.tolist(),counts=n.tolist()))
    npfile(blind/"table.npz",x=ext)
    write(blind/"blind.json",dict(cohort=sha(manifest.read_bytes()),table=sha((blind/"table.npz").read_bytes()),n=N))
    print(len(uniq),np.unique(n,return_counts=True),len(initial),sha(manifest.read_bytes()),
          sha((blind/"blind.json").read_bytes()),sha((blind/"table.npz").read_bytes()))

if __name__=="__main__":build(Path(sys.argv[1]),Path(sys.argv[2]))
