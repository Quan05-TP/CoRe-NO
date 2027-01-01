"""Vessel formal score. Verify all prediction hashes before accessing test pressure."""
from pathlib import Path
import sys,hashlib,zipfile,itertools,numpy as np
from . import vfit447 as f,visible445 as x,audit433 as a,full430 as full,vessel418 as v
from .registry import ar,save,table
from .report69 import archive
ROOT="measure448a"
METRICS=("relative","central","gradient","mae","mse","background","foreground","psnr")
METHODS=(*f.METHODS,*f.CONTROL)
def predictions(home):
    p=home/f.ROOT/"sealed.json"
    lock=(p.parent/"published.sha").read_text().strip()
    assert ar.stamp(p)==lock
    rec=ar.get(p)
    assert rec["test"]==ar.get(home/x.ROOT/"sealed.json")and rec["primary"]==f.PRIMARY
    result=np.full((2,len(METHODS),3,x.N,128,128),np.nan,dtype=np.float32)
    for row in rec["records"]:
        k,seed,mode=row["method"],row["seed"],row["budget"]
        q=p.parent/(f.label(k,seed,mode)+"_pred.npz")
        assert ar.stamp(q)==row["result"]
        idx=(f.BUDGETS.index(mode),METHODS.index(k),f.SEEDS.index(seed))
        with np.load(q,allow_pickle=False)as z:result[idx]=z["p"].reshape(x.N,128,128)
    q=p.parent/"analytic.npz"
    assert ar.stamp(q)==rec["analytic"]["sha"]
    assert rec["analytic"]["names"]==list(f.CONTROL)
    with np.load(q,allow_pickle=False)as z:result[:,len(f.METHODS):]=z["p"].reshape(1,-1,1,x.N,128,128)
    assert np.isfinite(result).all()and result.min()>=0. and result.max()<=1.
    return lock,result
def targets(home):
    z=full.source(home)
    doc=home/x.ROOT/"input.json"
    assert ar.stamp(doc)==ar.get(doc.parent/"sealed.json")["inputs"]
    m=ar.get(doc)
    values=[];waves=[]
    with zipfile.ZipFile(z)as src:
        for i,sha in enumerate(m["raw"]):
            raw=src.read(f"Vessel_Data/test/{2801+i}.mat")
            assert hashlib.sha256(raw).hexdigest()==sha
            w,p=v.read(raw)
            values.append(p);waves.append(w)
        _,ten=v.read(src.read("Vessel_Data/train/10.mat"))
    z=home/x.ROOT/"measure.npz"
    assert ar.stamp(z)==m["sha"]
    with np.load(z,allow_pickle=False)as d:assert np.array_equal(d["history"],np.stack(waves))
    train=np.concatenate([a.get(home,key)["image"]for key in ("train","val")]+[ten[None]])
    assert len(train)==2800
    return np.stack(values),train
def labels(pressure,comp):
    ind=np.arange(len(pressure))
    tiles=[]
    for image in pressure:
        px=image.reshape(4,32,4,32).swapaxes(1,2).reshape(16,32,32)
        tiles.append({hashlib.sha256(t.tobytes()).digest()for t in px if t.std()>.1})
    diag=a.groups(pressure)[1]
    for i in range(len(pressure)):
        for j in range(i):
            same=diag[i]==diag[j]or comp["internal"][i,j]>=.97 or len(tiles[i]&tiles[j])>=4
            if same:ind[ind==ind[i]]=ind[j]
    return ind
def metrics(pred,y):
    p=pred.astype(np.float64);v=y.astype(np.float64)
    err=p-v
    def rel(e,t):return np.linalg.norm(e.reshape(len(y),-1),axis=1)/np.linalg.norm(t.reshape(len(y),-1),axis=1).clip(1.e-12)
    def grad(t):return np.concatenate([np.diff(t,axis=j).reshape(len(t),-1)for j in (1,2)],1)
    mae=np.abs(err).mean((1,2))
    mse=(err**2).mean((1,2))
    def restricted(m):return np.sqrt((m*err**2).sum((1,2))/m.sum((1,2)).clip(1))
    return np.stack([rel(err,v),rel(err[:,32:96,32:96],v[:,32:96,32:96]),rel(grad(err),grad(v)),mae,
            mse,restricted(v<=.1),restricted(v>.1),-10.*np.log10(mse.clip(1.e-14))],axis=1)
def cluster_weights(group,rng,draws=20000):
    _,idx=np.unique(group,return_inverse=True)
    n=idx.max()+1
    count=rng.multinomial(n,np.ones(n)/n,size=draws)
    w=count[:,idx].astype(float)
    return w/w.sum(1,keepdims=True)
def report(home,root):
    lock,pred=predictions(home)
    y,train=targets(home)
    props,audit=a.compare(y,train)
    group=labels(y,audit)
    print("audit",props,"groups",len(set(group)),flush=True)
    loss=np.empty((*pred.shape[:-2],len(METRICS)))
    for idx in np.ndindex(*pred.shape[:3]):loss[idx]=metrics(pred[idx],y)
    assert np.isfinite(loss).all()
    sha=save(root/"private.npz",loss=loss,group=group,**audit)
    general=[];scores=[];paired=[];gates=[];checks=[]
    rng=np.random.default_rng(701173)
    for name,keep in (("official",np.ones(len(y),bool)),("screened",audit["clean"]),
                      ("overlap",~audit["clean"]),("near90",audit["near"]>=.90)):
        n=int(keep.sum());clusters=len(set(group[keep]))
        checks.append(dict(split=name,n=n,groups=clusters))
        if not n:
            if name=="screened":gates.append(False)
            continue
        w=cluster_weights(group[keep],rng)
        for i,budget in enumerate(f.BUDGETS):
            base=dict(split=name,n=n,groups=clusters,budget=budget)
            vals=loss[i][:,:,keep,:]
            avg=vals.mean(1)
            sums=avg.mean(1)
            for k,method in enumerate(METHODS):
                scores.append(dict(**base,method=method,**dict(zip(METRICS,sums[k]))))
            for j,metric in enumerate(METRICS):
                sign=-1. if metric=="psnr"else 1.
                fixed=(sums[1:,j]*sign).argmin()+1
                ref=sums[fixed,j];ours=sums[0,j]
                diffs=sign*(avg[1:,:,j]-avg[:1,:,j])
                reps=(w@diffs.T).min(1)
                lower,lo,hi=np.quantile(reps,[.0125,.025,.975])
                gains=sign*(vals[fixed,:,:,j]-vals[0,:,:,j]).mean(1)
                row=dict(**base,metric=metric,control=METHODS[fixed],ours=ours,baseline=ref,
                    delta=sign*(ref-ours),pct=100.*sign*(ref-ours)/max(ref,1.e-12),lo95=lo,hi95=hi,lo4=lower,
                    seed_wins=int((gains>0).sum()),rank=1+int(((sums[:,j]-ours)*sign<0).sum()))
                general.append(row)
                if j==0:
                    print(name,n,clusters,budget,METHODS[fixed],np.round([ours,ref,row["pct"],lo,hi,lower],7),row["seed_wins"],flush=True)
                    if name in ("official","screened"):gates.append(bool(lower>0 and row["seed_wins"]==3 and clusters>=25))
                for k,seed in enumerate(f.SEEDS):
                    paired.append(dict(**base,metric=metric,control=METHODS[fixed],seed=seed,ours=vals[0,k,:,j].mean(),
                                       baseline=vals[fixed,k,:,j].mean(),delta=gains[k]))
    table(root/"contrast.csv",general)
    table(root/"scores.csv",scores)
    table(root/"paired.csv",paired)
    table(root/"counts.csv",checks)
    files=["contrast.csv","scores.csv","paired.csv","counts.csv"]
    ok=bool(len(gates)==4 and all(gates))
    ar.put(root/"sealed.json",dict(source=lock,audit=props,targets=ar.sha(y.tobytes()),private=sha,passed=ok,
              scores={k:ar.stamp(root/k)for k in files}))
    print("passed",ok,"locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack448_")
if __name__=="__main__":
    home=Path(sys.argv[1])
    root=home/ROOT;root.mkdir(exist_ok=True)
    report(home,root)
