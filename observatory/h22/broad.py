"""CPU development on the complete source list with smaller folds and hidden widths.

Purely diagnostic. All models see the same group draws. No deployment data.
"""
import time,sys,json
from pathlib import Path
import torch
import numpy as np
from . import compare as C,supply,screen,bank,blocks
from ..h15 import fit as F
from ..h15.source import norm,rms

COUNTS=[8,8,256,160]

def dataset(sim,cross,mode):
    def read(name,key):
        n=COUNTS[screen.KINDS.index(name)] if key=="fit" else 1
        files=blocks.access(cross,name,key)[:n]
        if len(files)!=n:raise ValueError((key,name))
        pieces=[]
        for p in files:
            v=blocks.load(p)
            pieces.append(np.column_stack((v["x"],v["d"])) if key=="fit"else v["x"])
        return np.concatenate(pieces)
    d=C.H.data(sim,mode,'cpu')
    for k in bank.FOLDS:
        t=6144 if k=="fit"else 256
        d[k]=[(x[:t].clone(),y[:t].clone())for x,y in d[k]]
    d["aux"]={k:v[:6144].clone()for k,v in d["aux"].items()}
    raw={key:[read(n,key)for n in screen.KINDS]for key in ("fit","dev")}
    raw.update(cal=raw["dev"],design=raw["dev"])
    d=supply.augment(d,raw,mode,"cpu")
    d["dev"]=[(x[:192],y[:192])for x,y in d["dev"]]
    return d

@torch.no_grad()
def evaluate(model,data):
    x,y=zip(*data)
    z,s=norm(torch.cat(x))
    v=F.evaluate(model,z,128)*s
    result=[]
    for p,t in zip(v.split(list(map(len,x))),y):
        err=rms(p-t).mean()/rms(t).mean()
        result.append(100.*(1.-float(err)))
    return result

def experiment(d,hist,mode,tag,seed,steps,b=128,h=112,k=24,depth=3,cross=None,profile=None):
    C.N=b*10//16
    C.LINKS=b*6//16
    C.CROSSED=b//4
    F.seedall(seed)
    t=time.perf_counter()
    if tag=="Flow.Free":
        model=screen.build(d["fit"],mode,"Flow",h,k,depth)
    else:model=C.build(tag,mode,d,h,k,depth)
    rows,objective=C.tasks(tag,d)
    (z,y,_),counts=F.bundle(rows,seed,tag)
    opt=torch.optim.AdamW(model.parameters(),lr=.00165,weight_decay=.001)
    g=torch.Generator().manual_seed(491+seed)
    best=-np.inf
    curve=[]
    for i in range(1,steps+1):
        ids=supply.draw(counts,b,g,6)
        u=z.index_select(0,ids)
        w=y.index_select(0,ids)
        opt.zero_grad(set_to_none=True)
        loss=objective(model,u,w) if objective else F.op.objective(model(u),w)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        lr=.00021+.00144*(.5+.5*np.cos(np.pi*max(0.,(i-512)/max(1,steps-512))))
        for group in opt.param_groups:group["lr"]=lr
        opt.step()
        if i==steps or i%384==0 or i in (64,256,1024):
            model.eval()
            gain=evaluate(model,d["dev"])
            if not np.isfinite(gain).all():raise ValueError("nonfinite")
            if np.mean(gain)>best:
                saved=F.state(model)
                best=np.mean(gain)
                chosen=i
            curve.append([i,round(time.perf_counter()-t,2),gain])
            print(tag,i,curve[-1][1],round(np.mean(gain),2),np.round(gain[6:10],2),flush=True)
            model.train()
    model.eval()
    final=evaluate(model,list(hist.values()))
    if not np.isfinite(final).all():
        raise ValueError("bad final predictions")
    final_profile=profile(model) if profile else {}
    model.load_state_dict(saved)
    model.eval()
    v=evaluate(model,list(hist.values()))
    print(tag,mode,seed,chosen,np.round(v,2),flush=True)
    comparisons={}
    if isinstance(model,C.balance.Receiver):
        for option in ("NoForce","CommonForce","IndependentForce","MeanForce","Balance"):
            model.variant=option
            comparisons[option]=evaluate(model,list(hist.values()))
        model.variant=tag
        print(tag,"same fit",[(k,np.round(q,2))for k,q in comparisons.items()],flush=True)
    if isinstance(model,C.reveals.Reveal) and tag not in ("NoReveal","FinalReveal","DirectReveal"):
        from .revealtest import verify
        comparisons=verify(model,hist,cross,mode)
    return dict(method=tag,mode=mode,response=comparisons,curve=curve,choice=chosen,seed=seed,dev=best,
        final_profile=final_profile,fixed=dict(zip(hist,final)),score=dict(zip(hist,v)),depths=profile(model) if profile else {},trainable=sum(p.numel()for p in model.parameters()),
        duration=time.perf_counter()-t)

def run(sim,cross,out,mode,tags,steps,seeds):
    torch.set_num_threads(1)
    d=dataset(sim,cross,mode)
    hist=screen.history(sim,mode)
    from . import diagnose
    fields=diagnose.load(sim)
    profile=lambda model:diagnose.historical(model,hist,fields,mode)
    with out.open("x",encoding="utf8")as f:
        for j,seed in enumerate(seeds):
            for tag in tags[::(-1)**j]:
                r=experiment(d,hist,mode,tag,seed,steps,cross=cross,profile=profile)
                f.write(json.dumps(r,allow_nan=False)+"\n")
                f.flush()

if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),sys.argv[4],sys.argv[5].split(","),int(sys.argv[6]),
        list(map(int,sys.argv[7].split(","))))
