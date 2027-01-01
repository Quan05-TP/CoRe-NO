"""Exchange timed FD-DOT fits across hosts without altering fixed results."""
from pathlib import Path
import sys,torch,numpy as np
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
from . import fits429 as f,predict431 as p,risk424 as v
ROOT="swap449a"
def jobs(i):return [u for u in f.jobs(i^4)if u[-1]=="clock"]
def run(root,home,i):
    train=f.d.load(home,"train")
    t=tick()
    for job in jobs(i):f.fit(root,i,train,*job)
    del train
    x,geom,views=p.load(home/p.ROOT)
    m=views[0]
    for k,seed,mode in jobs(i):
        name=f.label(k,seed,mode)
        r=ar.get(root/(name+".json"))
        path=root/(name+".npz")
        assert ar.stamp(path)==r["sha"]
        model=f.build(k,seed)
        with np.load(path,allow_pickle=False)as z:model.load_state_dict({key:torch.from_numpy(z[key])for key in z.files})
        model.eval()
        start=tick()
        pred=[];risk=[]
        for j in range(0,p.N,64):
            a,b,c=(q[j:j+64]for q in (x,geom,m))
            z,u=v.score(model,a*c[...,None],b*c[...,None],c)
            pred.append(z)
            risk.append(u.flatten(1,2))
        seconds=tick()-start
        sha=save(root/(name+"_pred.npz"),prediction=torch.cat(pred).cpu().numpy(),risk=torch.cat(risk).cpu().numpy())
        ar.put(root/(name+"_pred.json"),dict(sha=sha,source=r["sha"],inference=seconds))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    out=[]
    for i in range(8):
        for k,seed,mode in jobs(i):
            name=f.label(k,seed,mode)
            rec=ar.get(root/(name+".json"))
            orig=ar.get(home/f.ROOT/(name+".json"))
            assert orig["slot"]==i^4 and rec["slot"]==i and rec["seconds"]>=f.WALL
            assert ar.stamp(root/(name+".npz"))==rec["sha"]
            q=ar.get(root/(name+"_pred.json"))
            assert q["source"]==rec["sha"] and ar.stamp(root/(name+"_pred.npz"))==q["sha"]
            out.append(dict(**rec,result=q["sha"],inference=q["inference"],old=orig["slot"],previous=orig["steps"]))
    assert len(set((q["method"],q["seed"])for q in out))==len(out)==24
    table(root/"timing.csv",out)
    ar.put(root/"sealed.json",dict(original=ar.stamp(home/p.ROOT/"sealed.json"),records=out))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["timing.csv","sealed.json"],"pack449_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
