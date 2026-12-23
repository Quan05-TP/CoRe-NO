"""Development folds only. Read no future evaluation rows."""
import numpy as np
from pathlib import Path
from hashlib import sha256

FOLDS=("fit","cal","dev","design")
HISTORY=("Wave-Layer","Wave-Gauss","pressure","maze","ocean","heating")
SOURCE=("widewave","wideflow","transport","thermalV","reflect","noslip","strata","rolls",
        "bumps","plumes","labyrinth","closed")
N=124
CENTER=np.arange(100).reshape(10,10)[3:7,3:7].ravel()+400
HIST="1a15975c2100c52b50de139a8e5eb8130b27adf5d6ecf2f6a28eeee5d14a73fc"

def dev(root):
    f=root/"historical.npz"
    if sha256(f.read_bytes()).hexdigest()!=HIST:raise ValueError("historical")
    with np.load(f,allow_pickle=False) as z:return {k:z[k] for k in HISTORY}

def rows(root,key):
    if key not in FOLDS:raise ValueError(key)
    with np.load(root/(key+".npz"),allow_pickle=False)as z:
        sizes=z["sizes"]
        x=z["rows"]
    if x.shape!=(sum(sizes),N+16)or len(sizes)!=len(SOURCE):raise ValueError("size")
    return np.split(x,np.cumsum(sizes)[:-1])

def labels(root,fit):
    fields=np.load(root/"motion.npy",allow_pickle=False,mmap_mode="r")
    v=fields.reshape(-1,500)
    if len(v)!=sum(map(len,fit[6:])):raise ValueError("shape")
    dense=np.split(v,np.cumsum([len(x)for x in fit[6:-1]]))
    for u,q in zip(dense,fit[6:]):
        if not np.array_equal(u[:,CENTER],q[:,N:]):raise ValueError("misaligned")
    return dense

def rms(x,axis=-1):
    return np.sqrt((x*x).mean(axis))

def geometry(mode):
    import json
    obj=json.loads(Path(__file__).with_name("geometry.json").read_bytes())
    col=np.asarray(obj["ids"][mode])
    plan=np.asarray(obj["grid"])[col]
    if len(col)!=75 or len(set(col))!=75:raise ValueError("plan")
    return plan,col

MODES=("Twelve","Thermal1Now")

def split(x):
    y=x[:,-16:].astype("f8")
    a=x[:,:75].astype("f8")
    a-=a.mean(1,keepdims=True)
    scale=rms(a).clip(1.e-10)
    z=a/scale[:,None]
    return z,y,scale

def select(x,mode):
    return x[:,np.r_[geometry(mode)[1],N+np.arange(16)]]

def status(y,a):
    t=rms(y)
    s=rms(a)
    e=rms(a-y)
    w=(y*a).mean(1)/s.clip(1.e-25)
    gain=lambda v:100*(1.-v.mean()/t.mean())
    return dict(gain=gain(e),positive=gain(np.sqrt((t*t-w.clip(0)**2).clip(0.))),
            axis=gain(np.sqrt((t*t-w*w).clip(0.))),size=np.mean(s)/np.mean(t),
            signed=(w>0).mean(),zero=(s==0).mean(),
            direction=(w/t.clip(1.e-30)).mean(),hit=(t>e).mean())
