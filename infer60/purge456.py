"""Secondary removal of shared optical supports. No retuning. Read PLAN456.md."""
from pathlib import Path
import sys,numpy as np,torch
from . import fits429 as f,predict431 as p,recheck455 as a,risk424 as v,groups454 as groups
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
ROOT="purge456a"
SEEDS=(24403,66751,94117)
BUDGETS=f.BUDGETS
STEPS=4800
WALL=240.
METHODS=f.net.METHODS
def jobs(slot):
    for j,seed in enumerate(SEEDS):
        for u in (0,1):
            k=(slot//4+j)%2
            pos=((slot%4)+4*u)^(1+k*4 if j==0 else 6^k*4 if j==1 else 3^k*4)
            yield METHODS[pos],seed,BUDGETS[k]

def prepare(home,root):
    # Evaluator only. Write the permitted training row indices, no test data.
    src=home/groups.ROOT/"sealed.json"
    q=a.read(home)
    keep=q["volume_newtrain"]&q["geometry_newtrain"]
    assert keep.dtype==np.bool_ and keep.shape==(50000,)and 0<int(keep.sum())<len(keep)
    ids=np.flatnonzero(keep)
    sha=save(root/"allowed.npz",ids=ids)
    r=dict(training=f.d.LOCK,audit=ar.stamp(src),count=len(ids),unique=len(set(q["train"][keep])),
        supports=len(set(q["train_shape"][keep])),sha=sha)
    ar.put(root/"filter.json",r)
    print("training",r,flush=True)
def inputs(root,home):
    info=ar.get(root/"filter.json")
    ids_file=root/"allowed.npz"
    assert ar.stamp(ids_file)==info["sha"]
    with np.load(ids_file,allow_pickle=False)as z:ids=z["ids"]
    assert np.all(np.diff(ids)>0) and len(ids)==info["count"] and 0<=ids[0]<=ids[-1]<50000
    src=home/f.d.DATA/"sealed.json"
    assert ar.stamp(src)==info["training"]==f.d.LOCK
    rd=ar.get(src)["data"]
    def take(k):
        meta=rd["train/"+k]
        path=src.parent/meta["file"]
        assert ar.stamp(path)==meta["sha"]
        t=np.load(path,allow_pickle=False,mmap_mode="r")
        assert t.shape[0]==50000
        return torch.from_numpy(t[ids]).cuda()
    x,g,y=map(take,"XPY")
    return x,g,torch.ones_like(x[...,0],dtype=torch.bool),y
@torch.no_grad()
def infer(root,i,job,x,geom,m,mid):
    k,seed,mode=job
    name=f.label(*job)
    r=ar.get(root/(name+".json"))
    path=root/(name+".npz")
    assert ar.stamp(path)==r["sha"]and r["slot"]==i
    dst=root/(name+"_pred.npz")
    doc=root/(name+"_pred.json")
    if doc.exists():
        prev=ar.get(doc)
        assert prev["source"]==r["sha"] and prev["mask"]==mid and ar.stamp(dst)==prev["sha"]
        return
    model=f.build(k,seed)
    with np.load(path,allow_pickle=False)as z:model.load_state_dict({key:torch.from_numpy(z[key])for key in z.files})
    model.eval()
    start=tick()
    pred=[];risk=[]
    for j in range(0,p.N,64):
        a0,b,c=(q[j:j+64]for q in (x,geom,m))
        z,u=v.score(model,a0*c[...,None],b*c[...,None],c)
        pred.append(z)
        risk.append(u.flatten(1,2))
    out=torch.cat(pred);stat=torch.cat(risk)
    sec=tick()-start
    assert out.shape==(p.N,25,25,12,2) and stat.shape==(p.N,100,8)
    assert torch.isfinite(out).all() and torch.isfinite(stat).all()
    sha=save(dst,prediction=out.cpu().numpy(),risk=stat.cpu().numpy())
    ar.put(doc,dict(sha=sha,source=r["sha"],mask=mid,inference=sec))
def run(root,home,i):
    f.STEPS=STEPS;f.WALL=WALL
    t=tick()
    train=inputs(root,home)
    for job in jobs(i):f.fit(root,i,train,*job)
    del train
    x,geom,views=p.load(home/p.ROOT)
    m=views[0];mid=ar.sha(m.cpu().numpy().tobytes())
    for job in jobs(i):infer(root,i,job,x,geom,m,mid)
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    out=[]
    orig=ar.get(home/p.ROOT/"sealed.json")
    for i in range(8):
        for key,seed,mode in jobs(i):
            name=f.label(key,seed,mode)
            d=ar.get(root/(name+".json"))
            z=ar.get(root/(name+"_pred.json"))
            assert d["steps"]==STEPS if mode=="steps"else WALL<=d["seconds"]
            assert (d["method"],d["seed"],d["budget"],d["slot"])==(key,seed,mode,i)
            assert ar.stamp(root/(name+".npz"))==d["sha"]==z["source"]
            assert ar.stamp(root/(name+"_pred.npz"))==z["sha"]
            out.append(dict(**d,result=z["sha"],inference=z["inference"],mask=z["mask"]))
    assert len(set((q["method"],q["seed"],q["budget"])for q in out))==len(out)==48
    assert len(set(q["result"]for q in out))==48
    assert set(q["mask"]for q in out)==set(q["mask"]for q in orig["records"]if q["layout"]=="official")
    assert ar.get(home/p.ROOT/"inputs.json")==orig["inputs"]
    for b in BUDGETS:
        for s in SEEDS:assert len(set(q["slot"]//4 for q in out if q["budget"]==b and q["seed"]==s))==1
    table(root/"timing.csv",out)
    ar.put(root/"sealed.json",dict(original=ar.stamp(home/p.ROOT/"sealed.json"),exclusion=ar.get(root/"filter.json"),records=out))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["timing.csv","sealed.json"],"pack456_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    elif job=="prepare":prepare(home,root)
    else:run(root,home,int(job))
