"""Local multi-objective development only, under fixed time and paired updates."""
from pathlib import Path
import time,sys,json
import numpy as np,torch
from ..h15 import fit
from ..h15.source import norm,rms
from ..h17 import archive
from ..h18 import bench,losses,optim,scout,alignment
from . import physical

def make(name,arm,data):
    if arm.startswith(("Cone.","Eikonal.","Recovery.","Inward.")):
        from . import modes
        return modes.build(name,arm,data)
    return scout.make(name,arm,data)

def dense(label):
    return label.startswith(("Cone.","Eikonal.","Recovery.","Inward."))or bench.dense(label)

@torch.no_grad()
def score(m,x,y):
    z,s=norm(x)
    p=fit.evaluate(m,z)*s
    u=rms(y).flatten()
    v=rms(p-y).flatten()
    r=rms(p).flatten()
    result=alignment.quality(m,x,y)
    order=u.argsort()
    for tag,i in zip(["q1","q2","q3","q4"],order.tensor_split(4)):
        result[tag]=[float(w[i].mean())for w in (u,v,r)]
    return result

def train(d,name,arm,secs,seed,batch=360,limit=150000):
    fit.seedall(seed)
    torch.cuda.empty_cache()
    start=time.monotonic()
    label,_,method=arm.partition("+")
    m=make(name,label,d).cuda()
    has=dense(label)
    n=4*batch//12 if has else 0
    if method:
        rows=physical.rows(d,2,method,has)
        def objective(model,a,y):return physical.learn(model,a,y,n,n//2,method)
    elif has:
        rows=losses.dense_rows(d,2)
        def objective(model,a,y):return losses.learn(model,a,y,n,n//2,"Consistency")
    else:
        rows=d["fit"]
        objective=None
    rec,_,early=optim.train(m,rows,d["dev"],seed,arm,cap=secs,base=fit.elapsed(start),limit=limit,
                        batch=batch,formal=True,fixed_steps=512,anneal=True,warm_lr=.00135,
                        npaired=2,objective=objective)
    return m,rec,early


def run(root,old,secs,seeds,arms,plans=bench.stock.PLANS,limit=150000):
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in plans:
            d=bench.data(root,name)
            dev=archive.load(old,name)
            for seed in seeds:
                for arm in arms:
                    m,rec,early=train(d,name,arm,secs,seed,limit=limit)
                    result={k:score(m,*v)for k,v in dev.items()}
                    if early is None:raise ValueError("no common checkpoint")
                    m.load_state_dict(early,strict=True)
                    checkpoints={k:alignment.quality(m,*v)for k,v in dev.items()}
                    selected=min(rec["checks"],key=lambda row:row[2])
                    print(json.dumps(dict(plan=name,seed=seed,model=arm,
                        panels=result,dev=rec["dev"],chosen=rec["chosen"],steps=rec["steps"],early=checkpoints,
                        new=selected[3][-4:],cost=rec["funding"])),flush=True)
                    del m,early
            del d

if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),
         tuple(map(int,sys.argv[4].split(","))),sys.argv[5:])
