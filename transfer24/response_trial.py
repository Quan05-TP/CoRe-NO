"""Fixed-compute controlled intervention trial. Do not read reserve labels."""
from pathlib import Path
from hashlib import sha256
import json,sys,time
import numpy as np
from . import quartets as T
P,Q,D,B = T.P,T.Q,T.D,T.B

DIGESTS = dict(zip(D.SPLITS,["e6065cdbb9ed0eb78bcd426d461b3c6727c9411eda1a4b1676b0c4de16579c7b","accc60619a27faf7fe5320eb8a6dd2b20ff3be5f727aff2b2ddc87342f231602","8922b7395e67b0d0b81cc910ba4cda990eb547a954f321630351394aa99d5cae","19732614916405b5b0a51e032775c4fad5034cc1ab093dfdb7424e72f9d6aa45"]))
SEEDS = tuple(898621+54347*j for j in range(8))
ARMS = ("Direct","Anchor","Contrast","Motion","Equal","Flat","Transfer",
        "Reach","Balanced","Untied","Flip","NoPhases","NoBands","Front")
FIXED = 8192
SECONDS = 82.
WIDTH = 160
STEP = ("step","timed")


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def prepare(root,key):
    if key not in ("fit","dev"):
        raise ValueError("training split")
    base = root/"intervene"
    f = base/(key+".json")
    if digest(f)!=DIGESTS[key]:
        raise ValueError("identity")
    a,b = D.SPLITS[key]
    rows = json.loads(f.read_bytes())
    if len(rows)!=b-a:
        raise ValueError("record count")
    dest = base/(key+".npy")
    tmp = dest.with_suffix(".part.npy")
    data = np.lib.format.open_memmap(tmp,mode="w+",dtype="f4",
              shape=(b-a,4,D.FRAMES,20,20))
    for j,(name,h,seconds,history) in enumerate(rows):
        path = D.location(root,j+a)
        if name!=path.name or h!=digest(path):
            raise ValueError("generator inventory")
        data[j] = D.open_one(root,j+a)[0]
    data.flush()
    del data
    if dest.exists():
        if digest(tmp)!=digest(dest):
            raise ValueError("training cache changed")
        tmp.unlink()
    else:
        tmp.replace(dest)
    print(key,digest(dest),flush=True)


def cache(root,key):
    f = root/"intervene"/(key+".npy")
    if f.name not in CACHES or digest(f)!=CACHES[f.name]:
        raise ValueError("training cache")
    return np.load(f,mmap_mode="r",allow_pickle=False)


def orbit(model,x):
    # Fixed, label-free completion at the few reflected sensor locations
    # without an exact counterpart. Use the first available later reading
    # at the same site, never after cutoff zero.
    r,c,t = T.N.action(model[1])
    out = []
    for a,b,s in zip(r,c,t):
        z = x[:,a]
        y = P.predict(model,z if s>0 else 1.-z)
        out.append(s*y[:,b])
    return np.stack(out,1)


def save(path,record,seed):
    model,weights,logs = record
    net,mode,arm,mu,sd,(sc,alpha) = model
    if any(w is None for w in weights):
        raise ValueError("missing budget")
    args = {f"w{k}_{i}":a for k,(_,v)in enumerate(weights) for i,a in enumerate(v)}
    for name,t in zip(("sc","a"),(sc,alpha)):
        args.update({f"{name}{i}":v for i,v in enumerate(t)})
    part = path.with_suffix(".part.npz")
    np.savez(part,mode=mode,arm=arm,seed=seed,logs=logs,mu=mu,sd=sd,
             chosen=[z[0]for z in weights],**args)
    part.replace(path)


def load(path,mode,arm,seed,which,steps=FIXED,seconds=SECONDS):
    j = STEP.index(which)
    with np.load(path,allow_pickle=False)as h:
        for k,val in zip(("mode","arm","seed"),(mode,arm,seed)):
            if h[k].item()!=val:
                raise ValueError("training identity")
        z = h["logs"]
        ix = z[:,0]<=steps if j==0 else z[:,3]<=seconds
        best = z[ix]
        if (not np.isfinite(z).all() or not len(best) or z[-1,0]<steps or
                z[-1,3]<seconds or z[-1,3]>max(3.*seconds,180.) or
                np.any(np.diff(z[:,3])<0.) or
                not np.array_equal(z[:,0],np.arange(256,256*(len(z)+1),256))):
            raise ValueError("schedule")
        chosen = best[(best[:,1]+best[:,2]).argmax(),0]
        if chosen!=h["chosen"][j]:
            raise ValueError("selection")
        mu,sd = h["mu"],h["sd"]
        net = T.N.Signal([len(mu)]+[WIDTH]*3+[203],np.random.default_rng(seed))
        for i,v in enumerate(net.params):
            w = h[f"w{j}_{i}"]
            if w.shape!=v.shape or not np.isfinite(w).all():
                raise ValueError("training weights")
            net.params[i] = w
        sc = tuple(h[f"sc{i}"]for i in range(3))
        alpha = tuple(h[f"a{i}"]for i in range(4))
        fees = [int(chosen),int(best[-1,0]),float(best[-1,-1]),float(z[-1,3])]
        return (net,mode,arm,mu,sd,(sc,alpha)),fees


CACHES = {"fit.npy":"f4b4f7ad0fb1aab3ded87766424c76282053977cff495cf56cbe9b1cc4fd6257",
          "dev.npy":"6beb56d638fbfb3423c78e948912ddc40d2681ce72c47444bdf71bca4693a201"}


def outfile(root,m,i,arm):
    if m not in B.MODES or i not in range(8)or arm not in ARMS:
        raise ValueError("identity")
    return root/"crossresponse"/m/f"s{i}"/(arm+".npz")


def jobs():
    for j in range(8):
        for n,m in enumerate(B.MODES):
            rng = np.random.default_rng(793431+149*j+773*n)
            for a in rng.permutation(ARMS):
                yield m,j,str(a)


def worker(root,start,stride):
    if not 0<=start<stride:
        raise ValueError("schedule")
    v = cache(root,"fit")
    dev = cache(root,"dev")
    rec = {m:Q.test_data(dev,m)for m in B.MODES}
    for idx,(m,j,arm) in enumerate(list(jobs())[start::stride]):
        path = outfile(root,m,j,arm)
        path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            block = T.fit(v,rec[m],m,arm,SEEDS[j],FIXED,SECONDS)
            save(path,block,SEEDS[j])
            del block
        models = [load(path,m,arm,SEEDS[j],w) for w in STEP]
        stats = [f for _,f in models]
        print(start,idx+1,m,j,arm,stats[0][0],stats[1][0],stats[1][1],
              *np.round([stats[0][2],stats[1][2],stats[1][3]],2),
              digest(path)[:12],flush=True)


def validate(root):
    lines = []
    for m,j,arm in jobs():
        f = outfile(root,m,j,arm)
        fees = [load(f,m,arm,SEEDS[j],k)[1] for k in STEP]
        lines.append([m,j,arm,digest(f),fees])
    target = root/"crossresponse"/"weights.json"
    if target.exists()and json.loads(target.read_bytes())!=lines:
        raise ValueError("changed weights")
    target.write_bytes((json.dumps(lines,indent=1)+"\n").encode())
    print(len(lines),digest(target))


if __name__=="__main__":
    root = Path(sys.argv[1])
    if sys.argv[2]=="prepare":
        for k in ("fit","dev"):
            prepare(root,k)
    elif sys.argv[2]=="validate":
        validate(root)
    else:
        worker(root,int(sys.argv[2]),int(sys.argv[3]))
