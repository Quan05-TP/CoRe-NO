"""Validation after the original FD-DOT test. No official test accesses."""
from pathlib import Path
import sys,time,torch,numpy as np
from . import fits429 as f,fast463 as model
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
ROOT="check464a"
KEYS=("physical","refine","gram","local2","ns4","ns8","cs4","cs6")
SEED=48743
orig=f.build
def build(k,s):
    if k in f.net.METHODS:return orig(k,s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(1)
    return model.Fast(k).cuda()
def jobs(i):
    for a in (0,1):yield KEYS[(i%4+4*a)^(0 if i<4 else 5)]
@torch.no_grad()
def evalmodel(net,val):
    net.eval()
    x,p,m,y=val
    t=tick()
    pred=torch.cat([net(a,b,c)for a,b,c in zip(x.split(64),p.split(64),m.split(64))])
    sec=tick()-t
    loss=f.d.accuracy(pred,y)
    out=dict(error=float(loss[:,:2].mean()),spatial=float(loss[:,2:].mean()),inference=sec,solution="",diagonal="",defect="")
    if isinstance(net,model.Fast):
        net.capture=True
        net(x[:32],p[:32],m[:32])
        u,v,w=np.mean(net.records,0)
        out.update(solution=float(u),diagonal=float(v),defect=float(w))
    assert torch.isfinite(pred).all()
    return out
def run(root,home,i):
    t=tick()
    f.build=build
    f.WALL=125.
    train=f.d.load(home,"train")
    val=f.d.batch(f.d.load(home,"val"))
    slot=root/("node"+str(i//4))
    slot.mkdir(exist_ok=True)
    records=[]
    for k in jobs(i):
        r=f.fit(slot,i,train,k,SEED,"clock")
        net=build(k,SEED)
        path=slot/(f.label(k,SEED,"clock")+".npz")
        assert ar.stamp(path)==r["sha"]
        with np.load(path,allow_pickle=False)as z:net.load_state_dict({key:torch.from_numpy(z[key])for key in z.files})
        metrics=evalmodel(net,val)
        print("validation",k,metrics,flush=True)
        records.append(dict(**r,**metrics))
    ar.put(root/f"r{i}.json",dict(records=records))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[]
    for i in range(8):
        for q in ar.get(root/f"r{i}.json")["records"]:
            assert q["slot"]==i and q["seconds"]>=125.
            r=root/("node"+str(i//4))/(f.label(q["method"],SEED,"clock")+".npz")
            assert ar.stamp(r)==q["sha"]
            rows.append(q)
    assert len(set((u["method"],u["slot"]//4)for u in rows))==len(rows)==16
    for k in KEYS:
        comp=[q for q in rows if q["method"]==k]
        print(k,[r["steps"]for r in comp],np.round([r["error"]for r in comp],6))
    table(root/"validation.csv",rows)
    ar.put(root/"sealed.json",dict(source=f.d.LOCK,records=rows))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json","validation.csv"],"pack464_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
