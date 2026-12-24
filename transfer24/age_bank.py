"""Train-only observations for independent response calibration and controls."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import time,json,sys
from . import crossing as G, response_trial as R
Q,B,D = R.Q,R.B,R.D
ARMS = R.ARMS
WEIGHTS = "edc7806b1ecf914c6b83ff6fa51db9dbcaff464aa477dcf3e153aabec32fbe58"
LEARN = "5217aa9552f195470f4820f8429d8d3fd0094fd8a31ab2081d9806690e78a469"


def data(root,fold,mode,supervised):
    if supervised and fold not in ("learn","screen"):
        raise ValueError("test supervision")
    path = root/G.NAME/(fold+".json")
    if fold=="learn"and R.digest(path)!=LEARN:
        raise ValueError("training")
    meta = json.loads(path.read_bytes())
    if len(meta)!=G.COUNTS[fold]:
        raise ValueError("missing")
    x,y,t = Q.S.grid(mode)[:3]
    if np.any(t>0) or np.any((5<=x)&(x<15)&(5<=y)&(y<15)) or np.min(t)<-12:
        raise ValueError("observation support")
    idx = (np.array(G.WINDOWS)+D.INJECT)
    inp = []
    dst = []
    for i,(name,digest,bill,h) in enumerate(meta):
        f = G.location(root,fold,i)
        if f.name!=name or R.digest(f)!=digest:
            raise ValueError("identity")
        with np.load(f,allow_pickle=False)as a:
            w = a["frame"]
            # order [start,grid,lag,width,sign]. Pairs are training-only.
            obs = w[:,:,idx[:,None]+t,x,y].transpose(0,2,1,3)
            inp.append(obs)
            if supervised:
                labels = w[:,:,idx+2,8:12,8:12]-w[:,:,idx+1,8:12,8:12]
                dst.append(labels.transpose(0,2,1,3,4))
    x = np.ascontiguousarray(np.stack(inp)).reshape(-1,75)
    y = np.stack(dst).reshape(-1,16).astype(float)if supervised else None
    return x,y


def library(root,x,mode,seed,budget,verify=True):
    ledger = root/"crossresponse"/"weights.json"
    if R.digest(ledger)!=WEIGHTS:
        raise ValueError("model receipt")
    files = {(m,j,arm):v for m,j,arm,*v in json.loads(ledger.read_bytes())}
    info = {}
    output = []
    for arm in ARMS:
        f = R.outfile(root,mode,seed,arm)
        digest,times = files[mode,seed,arm]
        if R.digest(f)!=digest:
            raise ValueError("weights")
        model,cost = R.load(f,mode,arm,R.SEEDS[seed],budget)
        if list(cost)!=times[R.STEP.index(budget)]:
            raise ValueError("budget")
        st = time.process_time()
        a = np.concatenate([R.orbit(model,x[k:k+256])for k in range(0,len(x),256)])
        info[arm] = [*cost,time.process_time()-st]
        if verify and not np.allclose(a[:1],R.orbit(model,x[:1]),atol=2.e-6,rtol=1.e-5):
            raise ArithmeticError("paired input")
        output.append(a.mean(1))
    return np.stack(output,1),info


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def folder(root,fold,mode,i,budget):
    return root/G.NAME/"reader"/fold/mode/(budget+str(i)+".npz")


def issue(root,fold,mode,indices):
    x,_ = data(root,fold,mode,False)
    source = digest(x)
    order = np.random.default_rng(847729).permutation(len(x))
    reverse = np.argsort(order)
    for i in indices:
        for budget in R.STEP:
            f = folder(root,fold,mode,i,budget)
            f.parent.mkdir(exist_ok=True,parents=True)
            if not f.exists():
                z,cost = library(root,x[order],mode,i,budget)
                tmp = f.with_suffix(".part.npz")
                np.savez(tmp,base=source,fold=fold,mode=mode,seed=i,weights=WEIGHTS,
                         budget=budget,p=z[reverse],charges=json.dumps(cost,allow_nan=False))
                tmp.replace(f)
            p,fees = read(root,fold,mode,i,budget,source)
            print("bank",fold,mode,i,budget,round(sum(v[-1]for v in fees.values()),3),flush=True)


def read(root,fold,mode,i,budget,source):
    f = folder(root,fold,mode,i,budget)
    with np.load(f,allow_pickle=False)as z:
        if tuple(z[k].item() for k in ("base","fold","mode","seed","weights","budget"))!=(
                source,fold,mode,i,WEIGHTS,budget):
            raise ValueError("cached calibration")
        p = z["p"]
        if p.shape!=(G.COUNTS[fold]*16,len(ARMS),16)or not np.isfinite(p).all():
            raise ArithmeticError("forecast")
        return p.astype(float),json.loads(str(z["charges"]))


if __name__=="__main__":
    root,fold,m = Path(sys.argv[1]),sys.argv[2],sys.argv[3]
    if fold=="test":
        raise ValueError("register before using archive")
    issue(root,fold,m,list(map(int,sys.argv[4:])))
