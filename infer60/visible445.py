"""Test features from sparse sensor histories only. Run after publishing the design."""
from pathlib import Path
import sys,zipfile,hashlib,torch,numpy as np,threading
from concurrent.futures import ThreadPoolExecutor
from . import full430 as full,vessel418 as v,bank441 as bank,recover442 as q
from .registry import ar,save
from .mesh303 import tick
ROOT="visible445a"
N=200
def measure(root,home):
    p=full.source(home)
    store=threading.local()
    def read(i):
        if not hasattr(store,"reader"):store.reader=zipfile.ZipFile(p)
        key=f"Vessel_Data/test/{i}.mat"
        item=store.reader.getinfo(key)
        assert item.file_size<14_000_000
        raw=store.reader.read(item)
        # Do not request p0, sensor_data or the DAS reconstruction.
        return v.read(raw,field=False),hashlib.sha256(raw).hexdigest()
    with ThreadPoolExecutor(5)as pool:
        Y,seals=zip(*pool.map(read,range(2801,3001)))
    y=np.stack(Y)
    assert y.shape==(N,32,1800)and (np.linalg.norm(y,axis=2)>0).all()
    sha=save(root/"measure.npz",history=y)
    ar.put(root/"input.json",dict(dataset=full.SHA,sha=sha,raw=list(seals)))
    print("loaded",sha,flush=True)
def load(root):
    p=root/"measure.npz"
    assert ar.stamp(p)==ar.get(root/"input.json")["sha"]
    with np.load(p,allow_pickle=False)as z:return torch.from_numpy(z["history"]).cuda()
def stage(root,home):
    t=tick()
    torch.backends.cuda.matmul.allow_tf32=False
    q.meta(home)
    wave=load(root)
    model=bank.Prepare(home)
    for k,rho in enumerate(bank.LEVELS):
        ref=q.matrix(home,q.meta(home),f"B{k}")
        assert (ref-model.B[rho]).abs().max()<.00025
        model.B[rho]=ref
    ready=tick()-t
    z=model.process(wave)
    sha=save(root/"features.npz",features=z.cpu().numpy())
    ar.put(root/"sealed.json",dict(source=ar.stamp(home/bank.ROOT/"sealed.json"),inputs=ar.stamp(root/"input.json"),
        sha=sha,n=len(z),setup=ready,seconds=tick()-t,processing=model.clocks))
    print("end",ar.stamp(root/"sealed.json"),model.clocks,flush=True)
def features(home):
    p=home/ROOT/"sealed.json"
    rec=ar.get(p)
    assert rec["source"]==ar.stamp(home/bank.ROOT/"sealed.json")and rec["n"]==N
    f=p.parent/"features.npz"
    assert ar.stamp(f)==rec["sha"]
    with np.load(f,allow_pickle=False)as z:return torch.from_numpy(z["features"]).cuda()
if __name__=="__main__":
    home=Path(sys.argv[1]);root=home/ROOT
    root.mkdir(exist_ok=True)
    if sys.argv[2]=="measure":measure(root,home)
    else:stage(root,home)
