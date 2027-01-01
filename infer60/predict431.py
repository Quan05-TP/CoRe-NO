"""Run the locked FD-DOT models on inputs only. No target array can be opened here."""
from pathlib import Path
import sys,time,torch,numpy as np
from . import optics408 as o,data413 as d,risk424 as v,fits429 as f
from .registry import ar,table,save
from .mesh303 import tick
from .report69 import archive
ROOT="predict431a"
LAYOUTS=("official","left","random")
N=5000
def stage(root,home):
    src=home/o.ROOT/"sealed.json"
    assert ar.stamp(src)==d.LOCK
    z=o.setup(home)
    assert ar.stamp(z)==ar.get(src)["source"]
    data={k:o.read(z,root,"test/"+k)for k in "XPm"}
    ar.put(root/"inputs.json",dict(data=data,training=d.LOCK))
    print("inputs",ar.stamp(root/"inputs.json"),flush=True)
def load(root):
    data=ar.get(root/"inputs.json")
    assert data["training"]==d.LOCK and set(data["data"])==set("XPm")
    def read(k):
        rec=data["data"][k]
        f=root/rec["file"]
        assert rec["file"]=="test."+k and ar.stamp(f)==rec["sha"]
        a=np.load(f,allow_pickle=False)
        assert list(a.shape)==rec["shape"] and len(a)==N
        return torch.tensor(a,device="cuda")
    x,p,m=map(read,"XPm")
    m=m.bool()
    assert m.shape==(N,256) and m.all(1).shape==(N,) and m.any(1).all()
    assert x[~m].abs().sum()==0 and p[~m].abs().sum()==0
    x,p=d.scale(x,p,m)
    views=(m,*v.select(p,m))
    assert (views[1].sum(1)==views[2].sum(1)).all()
    assert all((~u|m).all()and u.any(1).all()for u in views)
    return x,p,views
def restore(home,i,key,seed,mode):
    name=f.label(key,seed,mode)
    f0=home/f.ROOT/(name+".npz")
    r=ar.get(f0.with_suffix(".json"))
    assert (r["method"],r["seed"],r["budget"],r["slot"])==(key,seed,mode,i)
    assert ar.stamp(f0)==r["sha"]
    model=f.build(key,seed)
    with np.load(f0,allow_pickle=False)as z:model.load_state_dict({k:torch.from_numpy(z[k])for k in z.files})
    return name,r,model.eval()
@torch.no_grad()
def run(root,home,i):
    t=tick()
    x,p,masks=load(root)
    for key,seed,mode in f.jobs(i):
        t0=tick()
        name,r,model=restore(home,i,key,seed,mode)
        elapsed=tick()-t0
        for view,m in zip(LAYOUTS,masks):
            base=name+"_"+view
            dst=root/(base+".npz")
            path=root/(base+".json")
            mask_hash=ar.sha(m.cpu().numpy().tobytes())
            if path.exists():
                rec=ar.get(path)
                assert ar.stamp(dst)==rec["sha"] and rec["model"]==r["sha"] and rec["mask"]==mask_hash
                continue
            start=tick()
            pred=[];risk=[]
            for j in range(0,N,64):
                a,b,c=(q[j:j+64]for q in (x,p,m))
                z,u=v.score(model,a*c[...,None],b*c[...,None],c)
                pred.append(z)
                risk.append(u.flatten(1,2))
            prediction=torch.cat(pred)
            stat=torch.cat(risk)
            assert prediction.shape==(N,25,25,12,2)and stat.shape==(N,100,8)
            sec=tick()-start
            sha=save(dst,prediction=prediction.cpu().numpy(),risk=stat.cpu().numpy())
            row=dict(method=key,seed=seed,budget=mode,layout=view,slot=i,setup=elapsed,seconds=sec,
                     model=r["sha"],mask=mask_hash,sha=sha,count=N,positions=int(m.sum()))
            ar.put(path,row)
            print("infer",i,base,round(sec,3),round(tick()-t,2),flush=True)
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    fits=home/f.ROOT/"sealed.json"
    for j in range(120):
        if fits.exists():break
        time.sleep(2)
    src=ar.get(fits)
    assert src["training"]==d.LOCK and len(src["records"])==48
    out=[]
    for r in src["records"]:
        name=f.label(r["method"],r["seed"],r["budget"])
        for view in LAYOUTS:
            base=name+"_"+view
            q=ar.get(root/(base+".json"))
            assert all(r[k]==q[k]for k in ("method","seed","budget","slot"))
            assert q["model"]==r["sha"] and q["layout"]==view and q["count"]==N
            assert (root/(base+".npz")).stat().st_size>300000000
            out.append(q)
    for view in LAYOUTS:
        assert len(set(q["mask"]for q in out if q["layout"]==view))==1
    assert len(set(q["sha"]for q in out))==len(out)==144
    table(root/"times.csv",out)
    ar.put(root/"sealed.json",dict(training=ar.stamp(fits),inputs=ar.get(root/"inputs.json"),records=out))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json","times.csv"],"pack431_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="stage":stage(root,home)
    elif job=="summary":summary(root,home)
    else:run(root,home,int(job))
