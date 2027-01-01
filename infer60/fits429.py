"""48 predeclared end-state fits. No test records. Restartable per seed, arm and budget."""
from pathlib import Path
import sys,time,math,torch,numpy as np
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
from . import data413 as d,pair428 as net
from .trial422 import sector
ROOT="fits429a"
SEEDS=(54013,63079,79283)
BUDGETS=("steps","clock")
STEPS=8600
WALL=480.
def jobs(slot):
    # Every worker sees all three seeds once per budget. The two budgets rotate nodes.
    # The XOR schedule is a permutation of workers for each budget and seed.
    for j,seed in enumerate(SEEDS):
        for u in range(2):
            k=(u+(slot%2)+j)%2
            pos=slot^(4 if k else 0)^(2 if j==1 else 0)^(5 if j==2 else 0)
            yield net.METHODS[pos],seed,BUDGETS[k]
def label(key,seed,mode):return f"{key}_{seed}_{mode}"
def build(key,seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(1)
    return net.Model(key).cuda()
def fit(root,slot,train,key,seed,mode):
    name=label(key,seed,mode)
    dst=root/(name+".npz")
    log=root/(name+".json")
    if log.exists():
        r=ar.get(log)
        assert r["slot"]==slot and r["method"]==key and r["seed"]==seed and r["budget"]==mode
        assert ar.stamp(dst)==r["sha"]
        return r
    t=tick()
    model=build(key,seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.005,foreach=True)
    fp=[p for k,p in model.named_parameters() if not k.startswith("risk.")]
    rp=list(model.risk.parameters())
    rng=torch.Generator(device="cuda").manual_seed(seed*7+13)
    torch.cuda.reset_peak_memory_stats()
    t0=tick()
    elapsed=0.
    tstep=0.
    j=0;last=0
    print("begin",slot,key,seed,mode,flush=True)
    while True:
        j+=1
        x,p,m,y=d.sample(train,rng,48)
        m=sector(m,p,rng)
        x=x*m[...,None];p=p*m[...,None]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=model(x,p,m)
        e=z-y
        loss=e.square().mean()+.3*(e-e.mean((1,2,3),keepdim=True)).square().mean()+.025*net.risk_loss(model,e)
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(fp,1.5)
        torch.nn.utils.clip_grad_norm_(rp,.3)
        phase=j/STEPS if mode=="steps"else min(1.,(elapsed+(j-last-1)*tstep)/WALL)if j>1 else 0.
        lr=.001*min(1.,.08+j/180.)*(.1+.45*(1.+math.cos(math.pi*phase)))
        opt.param_groups[0]["lr"]=lr
        opt.step()
        if j==1 or j%10==0 or (mode=="clock"and elapsed>WALL-2.):
            new=tick()-t0
            tstep=(new-elapsed)/(j-last)if j>1 else 0.
            last=j
            elapsed=new
            if j==1 or j%1000==0:
                assert torch.isfinite(gn) and torch.isfinite(loss)
                print("step",slot,key,seed,mode,j,round(elapsed,2),round(float(loss),6),flush=True)
            if (mode=="clock"and elapsed>=WALL)or (mode=="steps"and j>=STEPS):break
    assert torch.isfinite(loss)and torch.isfinite(gn)
    elapsed=tick()-t0
    stamp=save(dst,**{k:v.detach().cpu().numpy()for k,v in model.state_dict().items()})
    obj=dict(method=key,seed=seed,budget=mode,steps=j,seconds=elapsed,setup=t0-t,slot=slot,
             parameters=sum(p.numel()for p in model.parameters()),peak=torch.cuda.max_memory_allocated(),
             sha=stamp,final_loss=float(loss))
    ar.put(log,obj)
    print("saved",slot,key,seed,mode,j,round(elapsed,2),flush=True)
    return obj
def run(root,home,i):
    start=tick()
    train=d.load(home,"train")
    init=tick()-start
    for q in jobs(i):fit(root,i,train,*q)
    print("end",i,init,round(tick()-start,1),flush=True)
def summary(root,home):
    rec=[]
    for i in range(8):
        for k,seed,mode in jobs(i):
            name=label(k,seed,mode)
            r=ar.get(root/(name+".json"))
            assert r["slot"]==i and ar.stamp(root/(name+".npz"))==r["sha"]
            assert r["steps"]==STEPS if mode=="steps"else r["seconds"]>=WALL
            rec.append(r)
    assert len(set((r["seed"],r["method"],r["budget"])for r in rec))==len(rec)==48
    table(root/"timing.csv",rec)
    ar.put(root/"sealed.json",dict(training=d.LOCK,records=rec))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["timing.csv","sealed.json"],"pack429_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
