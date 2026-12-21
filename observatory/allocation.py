"""Supplementary observation allocation on fixed H10 external observations.

Only source, queries and layouts are read under the supplied experiment root.
Run from the checkout with python -Bu -m observatory.allocation ROOT.
"""
from pathlib import Path
from io import BytesIO
from hashlib import sha256
import json
import sys
import os

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

from candidate import physics
from latent import bank
from evolve import panel
from . import stats

HERE = Path(__file__).resolve().parent
INDEX = HERE/"ranges.json"
FOLDS = ("Acoustic","RB","CFD")
TASKS = FOLDS+("Maze",)
LAYOUTS = ("H9","Shift")
DESIGNS = {"15x5":(15,5), "25x3":(25,3), "15x3":(15,3)}
ARMS = ("Ridge","KRR","Spectral","Hold")
REG = (0.01,0.1,1.,10.)
KERNELS = (0.5,1.,2.)
CENTER = np.arange(100).reshape(10,10)[3:7,3:7].ravel()
INTERIOR = np.indices((10,10)).reshape(2,-1).T + 5


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def data_file(root,stage):
    return root/stage/"manifest.json"


def canon(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def put(path,bits):
    if path.exists():
        if path.read_bytes()!=bits:
            raise ValueError("changed sealed allocation file "+path.name)
        return
    with path.open("xb") as f:
        f.write(bits)


def sites():
    """Common ten extra stations from maximin distances to both nested 15-site sets."""
    first = np.argwhere(panel.MASK)
    shifted = first.copy()
    shifted[(shifted==[4,4]).all(1)] = [4,5]
    candidates = np.indices((20,20)).reshape(2,-1).T
    candidates = candidates[((candidates<5)|(candidates>14)).any(1)]
    active = np.unique(np.vstack((first,shifted)),axis=0)
    for _ in range(10):
        d2 = ((candidates[:,None]-active[None])**2).sum(-1).min(1)
        active = np.vstack((active,candidates[np.argmax(d2)]))
    result = {}
    for tag,base in zip(LAYOUTS,(first,shifted)):
        result[tag] = {}
        for design,(n,_) in DESIGNS.items():
            arr = base if n==15 else np.vstack((base,active[-10:]))
            arr = np.unique(arr,axis=0)
            if len(arr)!=n or not ((arr<5)|(arr>14)).any(1).all():
                raise ValueError("invalid allocation")
            result[tag][design] = arr
    return result


def contracts(root):
    paths = [Path(__file__), HERE/"allocation_score.py", HERE/"ALLOCATION.md",
             HERE/"test_allocation.py", HERE/"verify_results.py", INDEX,
             Path(stats.__file__), Path(panel.__file__), Path(physics.__file__), Path(bank.__file__)]
    contract = {p.name:sha(p) for p in paths}
    index = json.loads(INDEX.read_bytes())
    for stage,keys in (("source",{f"{t}.{s}.npz" for t in FOLDS for s in ("train","val")}),
                       ("queries",{f"{t}.test.npz" for t in TASKS})):
        manifest = data_file(root,stage)
        pin = sha(manifest)
        if pin!=index["manifests"][stage]:
            raise ValueError("changed manifest "+stage)
        contract[stage+"/manifest.json"] = pin
        meta = json.loads(manifest.read_bytes())
        if set(meta)!=keys:
            raise ValueError("input manifest keys")
        for name in sorted(keys):
            if sha(root/stage/name)!=meta[name]["sha256"]:
                raise ValueError("input file "+name)
            contract[stage+"/"+name] = meta[name]["sha256"]
    for fold in FOLDS:
        name = "layouts/"+fold+".json"
        if json.loads((root/name).read_bytes())["H9"]!=np.argwhere(panel.MASK).tolist():
            raise ValueError("unexpected H9 sites")
        contract[name] = sha(root/name)
    return contract


def specification(root):
    geometry = {tag:{d:x.tolist() for d,x in entries.items()}
                for tag,entries in sites().items()}
    return dict(files=contracts(root),geometry=geometry,designs=DESIGNS,arms=ARMS,
                penalties=REG,kernel_scales=KERNELS,selection="first 24 sorted SHA256 per source",
                estimates="descriptive paired, 10000 draws, normalized by comparator")


def arrays(root,stage,task,split):
    if stage=="source" and split in ("train","val") and task in FOLDS:
        keys = {"x","y","group"}
    elif stage=="queries" and split=="test" and task in TASKS:
        keys = {"x","group"}
    else:
        raise ValueError("only source or unlabeled queries allowed")
    name = f"{task}.{split}.npz"
    entry = json.loads(data_file(root,stage).read_bytes())[name]
    bits = (root/stage/name).read_bytes()
    if sha256(bits).hexdigest()!=entry["sha256"]:
        raise ValueError("changed file "+name)
    n = {"train":192,"val":48,"test":64}[split]
    with np.load(BytesIO(bits),allow_pickle=False) as z:
        if set(z.files)!=keys or z["group"].tolist()!=entry["group"]:
            raise ValueError("inconsistent data order")
        x = z["x"]
        if x.shape!=(n,5,20,20) or x[:,:,5:15,5:15].any():
            raise ValueError("unexpected history")
        if split=="test":
            return x
        idx = (np.array(sorted(range(n),key=lambda i:sha256(entry["group"][i].encode()).digest())[:24])
               if split=="val" else np.arange(n))
        y = z["y"][idx]
        if y.shape!=(len(idx),2,100) or not np.isfinite(y).all():
            raise ValueError("unexpected source targets")
        return x[idx],y


def sources(root,fold,split):
    if fold not in FOLDS:
        raise ValueError("unexpected fold")
    values = [arrays(root,"source",t,split) for t in FOLDS if t!=fold]
    return tuple(np.concatenate(a,axis=0) for a in zip(*values))


def observe(x,xy,frames):
    if (x.ndim!=4 or x.shape[1:]!=(5,20,20) or (len(xy),frames) not in DESIGNS.values()
            or xy.shape!=(len(xy),2) or not np.issubdtype(xy.dtype,np.integer)
            or (xy<0).any() or (xy>=20).any() or not ((xy<5)|(xy>14)).any(1).all()
            or len(np.unique(xy,axis=0))!=len(xy)):
        raise ValueError("invalid allocation dimensions")
    r = x[:,-frames:,xy[:,0],xy[:,1]].astype("f8")
    if not np.isfinite(r).all():
        raise ValueError("nonfinite reading")
    mu = r[:,-1].mean(1,keepdims=True)[:,:,None]
    sd = np.maximum(1.e-8,np.sqrt(np.mean((r-mu)**2,axis=(1,2),keepdims=True)))
    return ((r-mu)/sd).reshape(len(x),-1),mu,sd


def loss(pred,y):
    """Source selection loss, identical center and field weights to H10."""
    def rel(z,t):
        def rms2(v):
            return (v.reshape(len(v),-1)**2).mean(1)+1.e-6
        return np.sqrt(rms2(z)/(rms2(t)+.01))
    err = pred-y
    d = err[:,1]-err[:,0]
    actual = y[:,1]-y[:,0]
    return float(np.mean(.4*rel(d[:,CENTER],actual[:,CENTER])+.2*rel(d,actual)
                         +.2*rel(err[:,:,CENTER],y[:,:,CENTER])+.2*rel(err,y)))


def squared(a,b):
    return np.maximum(0.,(a*a).sum(1,keepdims=True)+(b*b).sum(1)[None]-2*(a@b.T))


def fit(z,y,q,w,arm):
    """Use source fitting and selection splits only. No refit or test statistics."""
    a = y.reshape(len(y),-1)
    candidates = []
    if arm=="Ridge":
        mean,target = z.mean(0),a.mean(0)
        h = z-mean
        gram = h.T@h
        scale = max(1.e-12,np.trace(gram)/len(gram))
        for reg in REG:
            beta = np.linalg.solve(gram+scale*reg*np.eye(len(gram)),h.T@(a-target))
            def fn(v,b=beta):
                return ((v-mean)@b+target).reshape(len(v),2,100)
            candidates.append((loss(fn(q),w),reg,None,fn))
    elif arm=="KRR":
        d = squared(z,z)
        d0 = max(1.e-12,float(np.median(d[np.triu_indices(len(z),1)])))
        for length in KERNELS:
            rate = .5/(length**2*d0)
            K = np.exp(-d*rate)
            for reg in REG:
                beta = np.linalg.solve(K+reg*np.eye(len(K)),a)
                def fn(v,b=beta,s=rate):
                    return (np.exp(-squared(v,z)*s)@b).reshape(len(v),2,100)
                candidates.append((loss(fn(q),w),reg,length,fn))
    else:
        raise ValueError("unknown fitted baseline")
    if not np.isfinite([c[0] for c in candidates]).all():
        raise ValueError("nonfinite validation")
    idx = int(np.argmin([c[0] for c in candidates]))
    return candidates[idx][-1],dict(selected=idx,candidates=[
        dict(loss=v,reg=r,kernel_scale=h) for v,r,h,_ in candidates])


def spectral(xy,frames):
    """Dimension-independent H9 Physics control. No labels or fitted parameters."""
    n = len(xy)*frames
    obs = np.column_stack((np.tile(xy,(frames,1)),np.repeat(np.arange(1-frames,1),len(xy))))
    dst = np.column_stack((np.tile(INTERIOR,(2,1)),np.repeat([1,2],100)))
    delta = obs[:,None]-np.vstack((obs,dst))
    pairs,rev = np.unique(delta.reshape(-1,3),axis=0,return_inverse=True)
    laws = []
    for values,noise in physics._laws(pairs.T.astype(float)):
        kernel = values[rev].reshape(n,n+200)
        laws.append(bank._condition(kernel[:,:n]+noise*np.eye(n),kernel[:,n:]))
    if len(laws)!=72:
        raise ValueError("changed spectral law bank")
    maps,precision,det = (np.stack(v) for v in zip(*laws))

    def predict(z):
        offset = z.mean(1,keepdims=True)
        z = z-offset
        energy = np.einsum("lij,ij->il",z@precision,z)/(n-1)
        log = -.25*(det+(n-1)*np.log(energy.clip(1.e-15)))
        wt = np.exp(log-log.max(1,keepdims=True))
        wt /= wt.sum(1,keepdims=True)
        raw = (z@maps).transpose(1,0,2).reshape(len(z),72,2,100)
        pred = np.einsum("il,ilkj->ikj",wt,raw)
        center = pred.mean(1,keepdims=True)
        rapid = wt[:,:32].sum(1)[:,None,None]
        stretched = wt[:,48:].sum(1)[:,None,None]
        average = center.mean(2,keepdims=True)
        return (offset[:,:,None]+average+(center-average)*(.84+.10*rapid-.15*stretched)
                +(pred-center)*(.70+.26*rapid+.23*stretched))
    return predict


def names():
    return {"protocol.json","selection.json"} | {
        f"{t}.{tag}.{d}.npz" for t in TASKS for tag in LAYOUTS for d in DESIGNS}


def run(root):
    out = root/"allocation"
    out.mkdir(exist_ok=True)
    protocol = canon(specification(root))
    put(out/"protocol.json",protocol)
    print("allocation protocol",sha(out/"protocol.json"),flush=True)
    selections = {}
    for tag,geo in sites().items():
        for design,xy in geo.items():
            n,frames = DESIGNS[design]
            gp = spectral(xy,frames)
            for fold in FOLDS:
                train,y = sources(root,fold,"train")
                valid,w = sources(root,fold,"val")
                z,m,s = observe(train,xy,frames)
                v,vm,vs = observe(valid,xy,frames)
                if z.shape!=(384,n*frames) or v.shape!=(48,n*frames):
                    raise ValueError("wrong training set")
                models = {"Spectral":gp}
                for arm in ("Ridge","KRR"):
                    models[arm],details = fit(z,(y-m)/s,v,(w-vm)/vs,arm)
                    selections[f"{fold}.{tag}.{design}.{arm}"] = details
                for task in (("Acoustic","Maze") if fold=="Acoustic" else (fold,)):
                    query = arrays(root,"queries",task,"test")
                    values,mu,sd = observe(query,xy,frames)
                    rows = {k:fn(values)*sd+mu for k,fn in models.items()}
                    rows["Hold"] = np.repeat(rows["Spectral"].mean(1,keepdims=True),2,axis=1)
                    if any(a.shape!=(64,2,100) or not np.isfinite(a).all() for a in rows.values()):
                        raise ValueError("bad predictions")
                    b = BytesIO()
                    np.savez(b,**rows)
                    put(out/f"{task}.{tag}.{design}.npz",b.getvalue())
                print(fold,tag,design,"done",flush=True)
    put(out/"selection.json",canon(selections))
    if len(selections)!=36 or canon(specification(root))!=protocol:
        raise ValueError("allocation contract changed")
    files = {k:sha(out/k) for k in sorted(names())}
    if set(p.name for p in out.iterdir()) - {"seal.json"}!=set(files):
        raise ValueError("unexpected file")
    put(out/"seal.json",canon(files))
    print("allocation seal",sha(out/"seal.json"),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
