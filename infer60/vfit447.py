"""Official Vessel runs from fresh seeds, with separate update and training time caps."""
from pathlib import Path
import sys,math,time,torch,numpy as np
from . import visible445 as x,recover442 as q,test443 as dev
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
ROOT="vfit447a"
SEEDS=(12049,89047,135127)
BUDGETS=("steps","clock")
STEPS=5600
WALL=215.
BATCH=16
METHODS=("joint","gated","single","gradient","detail","unet","fista","no_map")
PRIMARY=METHODS[0]
CONTROL=("FISTA","ADMM","backprojection","FISTA128","ridge")
def jobs(slot):
    for j,seed in enumerate(SEEDS):
        for u in (0,1):
            k=(slot//4+j)%2
            pos=((slot%4)+4*u)^(1+k*4 if j==0 else 6^k*4 if j==1 else 3^k*4)
            yield METHODS[pos],seed,BUDGETS[k]
def label(key,seed,mode):return f"{key}_{seed}_{mode}"
def record(root,i,key,seed,mode):
    name=label(key,seed,mode)
    path=root/(name+".json")
    row=ar.get(path)
    assert (row["method"],row["seed"],row["budget"],row["slot"])==(key,seed,mode,i)
    assert row["steps"]==STEPS if mode=="steps"else row["elapsed"]>=WALL
    assert ar.stamp(root/(name+".npz"))==row["sha"]
    assert ar.stamp(root/(name+"_pred.npz"))==row["result"]
    return row
def fit(root,home,i,data,hold,key,seed,mode):
    name=label(key,seed,mode)
    log=root/(name+".json")
    if log.exists():return record(root,i,key,seed,mode)
    t=tick()
    model=q.build(home,key,seed)
    init=tick()-t
    rec=dev.train(model,*data,seed,STEPS if mode=="steps"else 0,WALL if mode=="clock"else 0.,BATCH,name)
    pred,sec=q.test(model,hold)
    sha=save(root/(name+".npz"),**{k:v.detach().cpu().numpy()for k,v in model.state_dict().items()})
    result=save(root/(name+"_pred.npz"),p=pred.cpu().numpy())
    obj=dict(method=key,slot=i,seed=seed,budget=mode,setup=init,sha=sha,result=result,inference=sec,**rec)
    ar.put(log,obj)
    print("saved",i,name,rec["steps"],round(rec["elapsed"],2),round(sec,3),flush=True)
def run(root,home,i):
    start=tick()
    data=q.load(home)
    hold=x.features(home)
    setup=tick()-start
    if i==0:
        base=torch.stack([hold[:,j].clamp(0.,1.)for j in (5,12,0,4,7)],0)
        sha=save(root/"analytic.npz",p=base.cpu().numpy())
        ar.put(root/"analytic.json",dict(names=list(CONTROL),sha=sha))
    for job in jobs(i):fit(root,home,i,data,hold,*job)
    print("end",i,round(setup,2),round(tick()-start,2),flush=True)
def summary(root,home):
    rows=[record(root,i,*job)for i in range(8)for job in jobs(i)]
    assert len(set((r["method"],r["seed"],r["budget"])for r in rows))==len(rows)==48
    assert len(set(r["result"]for r in rows))==48
    table(root/"timing.csv",rows)
    c=ar.get(root/"analytic.json")
    assert ar.stamp(root/"analytic.npz")==c["sha"]
    assert c["names"]==list(CONTROL)
    test=ar.get(home/x.ROOT/"sealed.json")
    assert test["source"]==ar.stamp(home/q.bank.ROOT/"sealed.json")
    ar.put(root/"sealed.json",dict(test=test,primary=PRIMARY,records=rows,analytic=c))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["timing.csv","sealed.json"],"pack447_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
