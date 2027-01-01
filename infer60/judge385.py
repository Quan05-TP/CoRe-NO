"""Four new matched continuation seeds on the same WaveBench development recordings."""
from pathlib import Path
import numpy as np
import math,sys,torch
from . import test380 as v,repeat384 as m
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
ROOT="judge385a"
LOCK="07cd76a17df70611d5079cb476e12159f0182943cda92637f9bff7f9e2fa3e4f"
def launch(root,home,i):
    t=v.warm()
    src=home/m.ROOT
    assert ar.stamp(src/"sealed.json")==LOCK
    rows=ar.get(src/"sealed.json")["items"]
    assert len(rows)==24
    wave=v.w.Wave()
    logs=[];arrays=[]
    for k in range(i,24,8):
        seed,j,method=m.JOBS[k]
        r=rows[k]
        assert (r["seed"],r["m"],r["method"])==(seed,j,method)
        assert ar.stamp(src/r["path"])==r["sha"]
        with np.load(src/r["path"],allow_pickle=False)as f:c=torch.from_numpy(f["c"]).cuda()
        run=ar.get(src/f"result{k}.json")
        assert run["sha"]==r["sha"]
        B=v.operator(wave,c)
        l,Q=v.spec(B@B.T)
        x=v.load(home,j,"dev","x")
        y=v.load(home,j,"dev","y")
        z=v.reduce(y.double(),v.resize())
        forward=z@B
        for damp,n in ((.01,64),(.01,16),(.03,16),(.001,16),(.0003,16)):
            view=v.View((B,Q,l),damp)
            val=view.measure(x)
            p=next(v.prox(view,val,True,.001,(n,)))[1]
            e=p-y
            den=y.norm(dim=1)
            vals=torch.stack([(forward-x).norm(dim=1)/x.norm(dim=1),e.norm(dim=1)/den,
               e[:,8192:].norm(dim=1)/den,e[:,:8192].norm(dim=1)/den,
               (v.reduce(p.double(),v.resize())@B-x).norm(dim=1)/x.norm(dim=1)],1).cpu().numpy()
            assert vals.shape==(500,5)and np.isfinite(vals).all()
            logs.append(dict(id=k,seed=seed,m=j,method=method,damping=damp,n=n,
                 seconds=run["stages"][-1]["seconds"],**dict(zip(("forward","image","deep","shallow","replay"),vals.mean(0)))))
            if n==64:arrays.append(vals)
        print("slot",k,method,round(logs[-5]["image"],6),flush=True)
    sha=save(root/f"rows{i}.npz",table=np.stack(arrays))
    ar.put(root/f"r{i}.json",dict(rows=logs,sha=sha))
    print("end",i,round(tick()-t,1),flush=True)
def summary(root,home):
    logs=[];raw=np.empty((24,500,5))
    for i in range(8):
        d=ar.get(root/f"r{i}.json")
        logs+=d["rows"]
        p=root/f"rows{i}.npz"
        assert ar.stamp(p)==d["sha"]
        with np.load(p,allow_pickle=False)as f:raw[i::8]=f["table"]
    table(root/"runs.csv",logs)
    rng=np.random.default_rng(221853)
    n=10000
    W=rng.multinomial(500,np.ones(500)/500,size=n)/500.
    S=rng.multinomial(4,np.ones(4)/4,size=n)/4.
    out=[];cost=[]
    v=raw.reshape(4,3,2,500,5)
    for j in range(4):
        z=v[:,j]if j<3 else v.mean(1)
        for k,field in enumerate(("forward","image","deep","shallow","replay")):
            gap=z[:,1,:,k]-z[:,0,:,k]
            draws=((W@gap.T)*S).sum(1)
            lo,hi=np.quantile(draws,[.025,.975])
            a=z[:,0,:,k].mean();b=z[:,1,:,k].mean()
            out.append(dict(m=j,endpoint=field,twin=a,profile=b,delta=b-a,reduction=100*(b-a)/b,
               lo=lo,hi=hi,wins=int((gap.mean(1)>0).sum()),n=500,seeds=4,sources=int((gap.mean(0)>0).sum())))
            if field in ("image","deep","forward"):
                print(j,field,*[round(float(x),6)for x in (a,b,lo,hi)],out[-1]["wins"])
        for key in ("twin","profile"):
            part=[r["seconds"]for r in logs if r["method"]==key and r["n"]==64 and (r["m"]==j or j==3)]
            cost.append(dict(m=j,method=key,n=len(part),mean=np.mean(part),total=sum(part)))
    table(root/"paired.csv",out)
    table(root/"times.csv",cost)
    files=["runs.csv","paired.csv","times.csv"]
    ar.put(root/"sealed.json",dict(source=LOCK,hashes={f:ar.stamp(root/f)for f in files},
       shards=[ar.get(root/f"r{i}.json")["sha"]for i in range(8)]))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack385_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:launch(root,home,int(job))
