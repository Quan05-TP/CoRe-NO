"""Additional archives. No fitting, no use of hidden responses for window selection."""
from pathlib import Path
import sys,json,io,hashlib
import numpy as np
from ..h15.ranges import sha,write,npfile

REV="324e0b3cab4d93ca4895cbbca32e6af898f5f9d6"
FOLDER="HEMEWS3D_S32_Z32_T320_fmax5_rot0_test"
HUG="https://huggingface.co/"
ELASTIC="lehmannfa/MIFNO"
MAT="RBC_data_test.mat"
URL="https://zenodo.org/records/15832023/files/"+MAT+"?download=1"
RBC="d7662f77afc5fd6c37bda94047eb7208"
CUTS=tuple(range(64,289,32))
CUTOFF=tuple(range(12,197,15))
SAMPLE=tuple(range(30000,30020))

def collect(root):
    import requests
    from ..h20.collect import parallel
    root.mkdir(parents=True,exist_ok=True)
    def fetch(url):
        r=requests.get(url,timeout=58)
        r.raise_for_status()
        return r.content
    if not (root/MAT).exists():
        buf=fetch(URL)
        if hashlib.md5(buf).hexdigest()!=RBC:raise ValueError(MAT)
        (root/MAT).write_bytes(buf)
    path=root/"elastic.json"
    if not path.exists():
        data=fetch(HUG+"api/models/"+ELASTIC+"/tree/"+REV+"/"+FOLDER)
        write(path,json.loads(data))
    bank=ledger(root)
    def get(i):
        name=FOLDER+"/sample%d.h5"%i
        f=root/Path(name).name
        a=bank[name]
        url=HUG+ELASTIC+"/resolve/"+REV+"/"+name
        buf=f.read_bytes()if f.exists()else fetch(url)
        if len(buf)!=a["size"]or sha(buf)!=a["lfs"]["oid"]:raise ValueError(f)
        if not f.exists():f.write_bytes(buf)
    parallel(SAMPLE,get,3)

def ledger(root):
    a=json.loads((root/"elastic.json").read_bytes())
    d={q['path']:q for q in a}
    if len(a)!=22 or len(d)!=22:raise ValueError("entries")
    if len({q['lfs']['oid']for q in a if q['path'].endswith('.h5')})!=20:raise ValueError("duplicates")
    return d

def weights(x):
    # Each projected pixel gets values only from its own side of both hole edges.
    e=np.r_[0.,(x[1:]+x[:-1])*.5,1.]
    i=np.arange(20)[:,None]/20
    w=(np.minimum(e[1:],i+.05)-np.maximum(e[:-1],i)).clip(0.)
    inner=lambda a:(a>=.25)&(a<.75)
    w*=inner(i+.025)==inner(x[None,:])
    if np.any(w.sum(1)<=0):raise ValueError("empty cell")
    return w/w.sum(1,keepdims=True)

def thermal(root):
    import scipy.io
    buf=(root/MAT).read_bytes()
    if hashlib.md5(buf).hexdigest()!=RBC:raise ValueError(MAT)
    d=scipy.io.loadmat(io.BytesIO(buf))
    if d["X_te"].shape!=(4257,201):raise ValueError("thermal")
    np.testing.assert_allclose(d["time_te"].ravel(),np.arange(201)*.5)
    q=d["X_te"].T.reshape(201,129,33)
    np.testing.assert_allclose(q[:,:,0],1.,atol=1.e-7)
    np.testing.assert_allclose(q[:,:,-1],0.,atol=1.e-7)
    x,z=[weights(np.linspace(0.,1.,n))for n in (129,33)]
    return (x@q@z.T).astype("f4"),sha(buf)

def elastic(root,i,bank):
    import h5py
    name="sample%d.h5"%i
    key=bank[FOLDER+"/"+name]
    src=(root/name).read_bytes()
    if sha(src)!=key["lfs"]["oid"]:raise ValueError("hash")
    with h5py.File(io.BytesIO(src),"r")as h:
        p=h["uZ"][:]
        if p.shape!=(32,32,320)or not np.isfinite(p).all():raise ValueError("elastic")
        signature=sha(h["a"][:].tobytes()+h["s"][:].tobytes()+h["moment"][:].tobytes())
    w=weights((np.arange(32)+.5)/32.)
    return (w@p.transpose(2,0,1)@w.T).astype("f4"),signature,sha(src)

def perm():
    return np.random.default_rng(786141).permutation(len(CUTS)*len(SAMPLE)+len(CUTOFF))

def release(root,private,out):
    from ..h20 import stream
    from ..h19 import convection
    bank=ledger(root)
    signs=set()
    rows=[]
    meta=[]
    def keep(key,i,cuts,arr,signature,pin):
        if signature in signs:raise ValueError("identity")
        signs.add(signature)
        idx=np.array(cuts)[:,None]+np.arange(-12,3)
        if (idx.min()<0 or idx.max()>=len(arr)or len(np.unique(idx))!=idx.size
            or not np.isfinite(arr).all()):raise ValueError("windows")
        fields=arr[idx]
        convection.save(private,key,i,fields,cuts=cuts,signature=signature,source_sha=pin)
        r=private/key
        p=json.loads((r/"proof"/f"{i}.json").read_bytes())
        a,b,t=np.transpose(stream.GRID)
        with np.load(r/"cache"/f"{i}.npz")as v:
            u=v["x"]
            if u[:,:,5:15,5:15].any():raise ValueError("interior")
            rows.append(u[:,12+t,a,b])
        meta.append(dict(key=key,index=i,n=len(idx),meta=p))
    for i in SAMPLE:keep("Elastic",i,CUTS,*elastic(root,i,bank))
    x,pin=thermal(root)
    keep("Convection",0,CUTOFF,x,pin,pin)
    z=np.vstack(rows)[perm()]
    if np.unique(z[:,:16],axis=0).shape[0]!=len(z)or not np.min(np.ptp(z[:,:16],axis=-1))>0:
        raise ValueError("pilot")
    path=private/"outgroup.json"
    write(path,dict(entries=meta))
    npfile(out/"extra.npz",x=z)
    write(out/"extra.json",dict(cohort=sha(path.read_bytes()),n=len(z),table=sha((out/"extra.npz").read_bytes())))
    print(len(z),len(signs),sha(path.read_bytes()),sha((out/"extra.json").read_bytes()))

if __name__=="__main__":
    if sys.argv[1]=="collect":collect(Path(sys.argv[2]))
    elif sys.argv[1]=="release":release(*map(Path,sys.argv[2:]))
    else:raise ValueError(sys.argv[1])
