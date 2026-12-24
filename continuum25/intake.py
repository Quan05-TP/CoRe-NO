"""Read and validate the simulation bank, keeping whole files together."""
from pathlib import Path
import hashlib,json,numpy as np
from .lattice import sites,check
FAMILIES=("strata","bumps","plume")
CORE=np.arange(160).reshape(4,4,10)[-1,:,3:7].ravel()
MODES=("Twelve","Thermal1Now","Cover","Event","Greedy","Pair","Shift","All")
AGES=2
VAR=4


def arrays():
    g=sites()
    z=json.loads(Path(__file__).with_name("arrays.json").read_bytes())
    if tuple(z)!=MODES:
        raise ValueError("arrays")
    w={k:np.asarray(v,dtype=np.int64)for k,v in z.items()}
    for a in w.values():
        check(g[a])
        if np.any(a<0)or np.max(a)>=len(g):
            raise ValueError("array outside")
    return w


def source(k,slot,i):
    if k=="plume":
        return 85477701084+i*101+slot*389807
    return 238195807113+int(k=="strata")*1500000+i*8+slot


def piece(bank,k,slot,i,g):
    f=bank/k/f"a{slot}_{i:04d}.npz"
    with np.load(f,allow_pickle=False)as a:
        s=a["rows"]
        expected=(40,2,4,973)if k=="plume"else (128,1,4,973)
        if (s.shape!=expected or s.dtype!=np.float32 or int(a["slot"])!=slot or
            int(a["i"])!=i or str(a["family"])!=k or
            int(a["seed"])!=source(k,slot,i) or not np.array_equal(a["grid"],g)
            or not np.isfinite(s).all() or np.abs(s).max()>=10):
            raise ValueError(str(f))
        return s.reshape(-1,4,s.shape[-1])


def tag(a):
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


def subset(bank,k,count,shift,ids,report=None):
    g=sites()
    v=np.r_[ids,np.arange(len(g),len(g)+160)]
    ng=80 if k=="plume"else 128
    table=np.empty((count*8*ng,4,len(v)),np.float32)
    h=hashlib.sha256()
    for a in range(count):
        i=shift+a
        for slot in range(8):
            b=a*8+slot
            z=piece(bank,k,slot,i,g)
            h.update(z.data)
            table[b*ng:(b+1)*ng]=z[...,v]
        if report and (a+1)%128==0:
            report(k,a+1,shift,flush=True)
    return table,h.hexdigest()
