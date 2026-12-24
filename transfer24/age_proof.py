"""Blind forecasts using only the observable portion of the new groups."""
from pathlib import Path
import sys,time,json
import numpy as np
from . import age_fit as Z, age_gain as F
A,M,R,B=Z.A,Z.M,Z.R,Z.B
EXTRA=("Mean14","Mean12","Mean26","Scalar","Static","Motion","Stack")
NAMES=(*M.ARMS,*("old."+a for a in A.ARMS),*EXTRA)


def route(root):
    return root/Z.BASE


def manifest(root,pin,ledger):
    Z.dossier(root,pin)
    f=route(root)/"weights.json"
    if Z.digest(f)!=ledger:
        raise ValueError("locked models")
    v=json.loads(f.read_bytes())
    if [tuple(r[:3])for r in v]!=list(Z.jobs()):
        raise ValueError("incomplete run")
    return {(m,j,a):(d,c)for m,j,a,d,c in v}


def file(root,mode,j,budget):
    return route(root)/"blind"/mode/(budget+str(j)+".npz")


def emit(x,model):
    # No training partner is passed. The reordering audit tests variation
    # in batch composition including a single query.
    def call(g):
        return R.orbit(model,g).mean(1)
    z=np.concatenate([call(x[k:k+256])for k in range(0,len(x),256)])
    if not np.allclose(z[:1],call(x[:1]),rtol=1.e-5,atol=2.e-6):
        raise ArithmeticError("partner dependence")
    return z


def entries(root,pin,weights,x,mode,j,budget):
    p,price=[],{}
    for arm in M.ARMS:
        f=Z.output(root,mode,j,arm)
        sig,rate=weights[mode,j,arm]
        if sig!=Z.digest(f):
            raise ValueError("weights changed")
        model,cost=Z.read(f,mode,j,arm,pin,budget)
        if cost!=rate[Z.BUDGET.index(budget)]:
            raise ValueError("budget changed")
        t=time.process_time()
        z=emit(x,model)
        price[arm]=cost+[time.process_time()-t]
        p.append(z)
    return np.stack(p,1).astype(float),price


def combine(x,new,old,data,mode):
    # Every calibration coefficient is fit only using earlier models
    # on the learn partition. No new checkpoint is fitted to test data.
    values=[old.mean(1),new.mean(1),np.concatenate([new,old],1).mean(1)]
    tick={}
    for method in EXTRA[3:]:
        start=time.process_time()
        rows,s=F.moments(*data,mode,method)
        beta=F.fit(rows)
        out=[]
        for k in range(0,len(x),512):
            design,_=F.design(x[k:k+512],old[k:k+512],mode,method,s)
            out.append(design@beta)
        tick[method]=time.process_time()-start
        values.append(np.concatenate(out))
    return np.concatenate([new,old,np.stack(values,1)],1),tick


def read(f,pin,ledger,mode,j,budget,source):
    with np.load(f,allow_pickle=False)as a:
        if [a[k].item()for k in ("pin","weights","mode","seed","budget","input")]!=[
                pin,ledger,mode,j,budget,source]or list(a["names"])!=list(NAMES):
            raise ValueError("mismatch")
        p=a["yhat"]
        if p.shape!=(8192,len(NAMES),16) or not np.isfinite(p).all():
            raise ValueError("nonfinite")
        fees=json.loads(str(a["fees"]))
    return p,fees


def forecast(root,pin,ledger,mode,ids):
    if mode not in B.MODES:
        raise ValueError("geometry")
    weights=manifest(root,pin,ledger)
    x,_=Z.data(root,"test",mode)
    src=A.digest(x)
    order=np.random.default_rng(198125).permutation(len(x))
    restore=np.argsort(order)
    train,label=Z.data(root,"learn",mode)
    for j in ids:
        for b in Z.BUDGET:
            f=file(root,mode,j,b)
            if not f.exists():
                start=time.process_time()
                old,cost=A.read(root,"test",mode,j,b,src)
                d,_=A.read(root,"learn",mode,j,b,A.digest(train))
                new,rate=entries(root,pin,weights,x[order],mode,j,b)
                p,added=combine(x[order],new,old[order],(train,d,label),mode)
                info=dict(matched=rate,earlier=cost,extra=added,full=time.process_time()-start)
                f.parent.mkdir(exist_ok=True,parents=True)
                tmp=f.with_suffix(".tmp.npz")
                np.savez(tmp,input=src,pin=pin,weights=ledger,mode=mode,seed=j,budget=b,
                         names=NAMES,yhat=p[restore],fees=json.dumps(info,allow_nan=False))
                tmp.replace(f)
            p,info=read(f,pin,ledger,mode,j,b,src)
            print(mode,j,b,round(info["full"],3),Z.digest(f)[:10],flush=True)
            del p


def seal(root,pin,ledger):
    manifest(root,pin,ledger)
    rows=[]
    for m in B.MODES:
        x,_=Z.data(root,"test",m)
        for j in range(8):
            for b in Z.BUDGET:
                f=file(root,m,j,b)
                read(f,pin,ledger,m,j,b,A.digest(x))
                rows.append([m,j,b,Z.digest(f)])
    z=dict(records=rows,weights=ledger,plan=pin,
           script=Z.digest(Path(__file__)),names=NAMES)
    f=route(root)/"blind.json"
    if f.exists() and json.loads(f.read_bytes())!=json.loads(json.dumps(z)):
        raise ValueError("forecast altered")
    f.write_bytes((json.dumps(z,indent=1)+"\n").encode())
    print(len(rows),Z.digest(f),flush=True)


def verify(root,forecast_id):
    f=route(root)/"blind.json"
    if Z.digest(f)!=forecast_id:
        raise ValueError("blind digest")
    z=json.loads(f.read_bytes())
    if z["script"]!=Z.digest(Path(__file__)):
        raise ValueError("changed")
    seal(root,z["plan"],z["weights"])
    return z["plan"],z["weights"]


if __name__=="__main__":
    root=Path(sys.argv[1])
    pin,ledger,mode=sys.argv[2:5]
    if mode=="seal":
        seal(root,pin,ledger)
    else:
        forecast(root,pin,ledger,mode,list(map(int,sys.argv[5:]))or range(8))
