"""Fixed intervention runs and log commitments. No test-set scores."""
from pathlib import Path
from hashlib import sha256
import sys,json,time
import numpy as np
from . import age_metric as M
H,A,B,R,P=M.H,M.A,M.B,M.R,M.P
FOLDS=dict(zip(("learn","screen","test"),["5217aa9552f195470f4820f8429d8d3fd0094fd8a31ab2081d9806690e78a469","722dbf66060b8c8bfe723a48b50260e50db7d3343c634030a37757b1f02cbd82","3f38da4311c9c11e63bfd7cd224c899552df0b1c11ddd6688797a141229b37e5"]))
STEPS,SECS=M.STEPS,M.SECONDS
BASE="contrast"
BUDGET=("step","timed")


def digest(f):
    h=sha256()
    with f.open("rb")as stream:
        for u in iter(lambda:stream.read(1048576),b""):
            h.update(u)
    return h.hexdigest()


def data(root,fold,m):
    if R.digest(root/"age"/(fold+".json"))!=FOLDS[fold]:
        raise ValueError("changed split")
    return A.data(root,fold,m,fold!="test")


def source(root):
    return root/"augmented"/f"base{M.K}.npy"


def receipts(root):
    f=source(root)
    z=f.parent/f"receipt{M.K}.json"
    if len(json.loads(z.read_bytes()))!=M.K:
        raise ValueError("training count")
    return dict(population=FOLDS,base=digest(f),list=digest(z))


def programs():
    p=Path(__file__).parent
    return {f.name:digest(f) for f in sorted(p.glob("*.py"))
            if not f.name.startswith(("score_","test_","analysis_","age_score","age_proof"))}


def setup(root):
    z=dict(data=receipts(root),code=programs(),seeds=M.SEEDS,arms=list(M.ARMS),steps=STEPS,
            seconds=SECS,modes=list(B.MODES),major=M.PRIMARY)
    f=root/BASE/"plan.json"
    f.parent.mkdir(exist_ok=True)
    if f.exists()and json.loads(f.read_bytes())!=z:
        raise ValueError("setup changed")
    f.write_bytes((json.dumps(z,indent=1,sort_keys=True)+"\n").encode())
    print("config",digest(f),z["data"]["base"],flush=True)


def dossier(root,pin):
    f=root/BASE/"plan.json"
    if digest(f)!=pin:
        raise ValueError("input pin")
    d=json.loads(f.read_bytes())
    if d["code"]!=programs()or d["data"]!=receipts(root):
        raise ValueError("changed training")
    return d


def output(root,mode,j,arm):
    return root/BASE/mode/f"{j}"/(arm+".npz")


def jobs():
    # Balanced strata across workers even when stride is a multiple of 2.
    rng=np.random.default_rng(771962)
    for j in range(8):
        r=[(m,j,a)for m in B.MODES for a in M.ARMS]
        rng.shuffle(r)
        yield from r


def charge(log,selected):
    if (log.ndim!=2 or log.shape[1]!=5 or not np.isfinite(log).all()
            or not np.array_equal(log[:,0],256*np.arange(1,len(log)+1))
            or not np.all(np.diff(log[:,4])>0)or log[-1,0]<STEPS or log[-1,4]<SECS):
        raise ValueError("training ledger")
    a=log[log[:,0]<=STEPS]
    b=log[log[:,4]<=SECS]
    if not len(b):
        raise ValueError("no timed candidate")
    v=b[:,1]+b[:,2]+.2*b[:,3]
    if selected[0]!=a[-1,0]or selected[1]!=b[np.argmax(v),0]:
        raise ValueError("selection mismatch")
    return [[int(i),int(t[-1,0]),float(t[-1,-1]),float(log[-1,-1])]
             for i,t in zip(selected,(a,b))]


def save(file,record,seed,pin):
    model,states,rows,r=record
    net,mode,arm,mu,sd,alpha=model
    if any(item is None for item in states):
        raise ValueError("training incomplete")
    params=dict(pin=pin,mode=mode,arm=arm,seed=seed,mean=mu,sd=sd,selected=[s[0]for s in states],
             estimates=r,steps=STEPS,seconds=SECS,history=np.array(rows))
    charge(params["history"],params["selected"])
    for j,(_,val)in enumerate(states):
        params.update({f"k{j}_{i}":a for i,a in enumerate(val)})
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp=file.with_suffix(".tmp.npz")
    np.savez(tmp,**params)
    tmp.replace(file)


def read(file,mode,j,arm,pin,budget):
    with np.load(file,allow_pickle=False)as a:
        if [a[k].item()for k in ("mode","arm","pin","seed","steps","seconds")]!=[
                                  mode,arm,pin,M.SEEDS[j],STEPS,SECS]:
            raise ValueError("training metadata")
        price=charge(a["history"],a["selected"])
        if a["estimates"].shape!=(320,2) or not np.isfinite(a["estimates"]).all():
            raise ValueError("calibration")
        mu,sd=a["mean"],a["sd"]
        net=M.T.N.Signal([len(mu),160,160,160,203],np.random.default_rng(M.SEEDS[j]))
        idx=BUDGET.index(budget)
        w=[a[f"k{idx}_{i}"]for i in range(net.n)]
        if any(x.shape!=y.shape or not np.isfinite(y).all()for x,y in zip(net.params,w)):
            raise ValueError("parameters")
        net.params=w
        # The current arms all decode the same strip; alpha only
        # affects training. Do not silently use the split-branch decoder.
        if arm in R.Q.ARMS:
            raise ValueError("wrong decoder")
        return (net,mode,arm,mu,sd,None),price[idx]


def worker(root,pin,num,stride):
    if not 0<=num<stride:
        raise ValueError("stride")
    dossier(root,pin)
    v=np.load(source(root),mmap_mode="r",allow_pickle=False)
    if v.shape!=(M.K,4,23,20,20)or v.dtype!=np.float32:
        raise ValueError("bad train")
    val={m:data(root,"learn",m)for m in B.MODES}
    for i,(m,j,arm) in enumerate(jobs()):
        if i%stride!=num:
            continue
        f=output(root,m,j,arm)
        if not f.exists():
            print("start",i,m,j,arm,flush=True)
            r=M.fit(v,val[m],m,arm,M.SEEDS[j],STEPS,SECS)
            save(f,r,M.SEEDS[j],pin)
        a,b=[read(f,m,j,arm,pin,t)[1]for t in BUDGET]
        print("done",i,m,j,arm,round(a[2],2),*b[:2],round(b[3],2),digest(f)[:16],flush=True)


def seal(root,pin):
    dossier(root,pin)
    rows=[]
    for m,j,arm in jobs():
        f=output(root,m,j,arm)
        rows.append([m,j,arm,digest(f),[read(f,m,j,arm,pin,b)[1]for b in BUDGET]])
    f=root/BASE/"weights.json"
    if f.exists()and json.loads(f.read_bytes())!=rows:
        raise ValueError("change")
    f.write_bytes((json.dumps(rows,indent=1)+"\n").encode())
    print("models",len(rows),digest(f),flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    if sys.argv[2]=="setup":
        setup(root)
    elif sys.argv[2]=="seal":
        seal(root,sys.argv[3])
    elif sys.argv[2]=="train":
        worker(root,sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
    else:
        raise ValueError("action")
