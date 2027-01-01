"""Validation-only pilot and common fit code. No access to public test records."""
from pathlib import Path
import sys,time,math,torch,numpy as np
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
from . import recover442 as q
ROOT="test443a"
SEED=23071
def train(model,features,truth,n,seed,limit,wall,batch,label,monitor=False):
    rng=torch.Generator(device="cuda").manual_seed(seed*7+713)
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.002,foreach=True)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t=tick()
    last=0;j=0;step=0.;elapsed=0.
    print("train",label,model.key,n,flush=True)
    while True:
        j+=1
        ids=torch.randint(n,(batch,),device="cuda",generator=rng)
        x=features[ids];z=truth[ids]
        opt.zero_grad(set_to_none=True)
        stages=model(x,True)
        value=q.loss(stages,z)
        value.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        frac=j/limit if limit else min(1.,(elapsed+(j-last-1)*step)/wall)
        opt.param_groups[0]["lr"]=.0008*min(1.,.1+j/120.)*(.06+.47*(1+math.cos(frac*math.pi)))
        opt.step()
        if j==1 or j%10==0 or (wall and elapsed>=wall-1.5) or (limit and j==limit):
            now=tick()-t
            step=(now-elapsed)/(j-last) if j>1 else 0.
            elapsed=now;last=j
            if j==1 or j%500==0:
                assert torch.isfinite(norm)and torch.isfinite(value)
                print("step",label,j,round(elapsed,3),round(float(value),6),flush=True)
            if (wall and elapsed>=wall)or(limit and j>=limit):break
    assert torch.isfinite(value)and torch.isfinite(norm)
    return dict(steps=j,elapsed=tick()-t,peak=torch.cuda.max_memory_allocated(),loss=float(value),
        parameters=sum(p.numel()for p in model.parameters()))
def run(root,home,i):
    t=tick()
    features,truth,n=q.load(home)
    key=q.METHODS[i]
    model=q.build(home,key,SEED)
    ready=tick()-t
    rec=train(model,features,truth,n,SEED,1600,0.,16,i)
    report=q.test(model,features[n:],truth[n:])
    sha=save(root/f"weights{i}.npz",**{k:v.detach().cpu().numpy()for k,v in model.state_dict().items()})
    obj=dict(key=key,slot=i,seed=SEED,setup=ready,sha=sha,**rec,**report)
    ar.put(root/f"r{i}.json",obj)
    print("end",i,key,report,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[ar.get(root/f"r{i}.json")for i in range(8)]
    for i,r in enumerate(rows):
        assert r["key"]==q.METHODS[i]and ar.stamp(root/f"weights{i}.npz")==r["sha"]
        print(i,r["key"],round(r["relative"],7),round(r["elapsed"],2),r["parameters"],flush=True)
    table(root/"validation.csv",rows)
    ar.put(root/"sealed.json",dict(source=ar.stamp(home/q.bank.ROOT/"sealed.json"),records=rows))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["validation.csv","sealed.json"],"pack443_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
