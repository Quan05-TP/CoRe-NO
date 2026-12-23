"""Local diagnostic runs using frozen historical inputs, never a reserved test row."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch

from observatory.h15 import fit as F
from observatory.h15.source import rms,norm
from observatory.h22 import bank as B, supply as S, broad, blocks, screen, diagnose, compare, offset
from . import transport as T, dual as D


def compact(sim,cross,mode):
    # Match the reduced CPU development folds without instantiating the
    # entire simulation bank twice. Hold no data from design, cal or test.
    keys=B.geometry(mode)[1]
    d={"aux":{}}
    for fold,limit in [("fit",6144),("dev",256)]:
        prior=B.rows(sim,fold)
        if fold=="fit":
            for j,q in enumerate(B.labels(sim,prior)):
                d["aux"][10+j]=torch.tensor(q[:limit].copy(),dtype=torch.float32)
        pieces=[(torch.tensor(a[:limit,keys],dtype=torch.float32).contiguous(),
                 torch.tensor(a[:limit,124:140],dtype=torch.float32).contiguous()) for a in prior]
        extra=[]
        for j,name in enumerate(screen.KINDS):
            n=broad.COUNTS[j] if fold=="fit"else 1
            files=blocks.access(cross,name,fold)[:n]
            if len(files)!=n:raise ValueError("file count")
            parts=[blocks.load(f) for f in files]
            u=np.concatenate([p["x"] for p in parts])
            extra.append((torch.tensor(u[:,keys],dtype=torch.float32).contiguous(),
                          torch.tensor(u[:,124:140],dtype=torch.float32).contiguous()))
            if fold=="fit":
                t=torch.tensor(np.concatenate([p["d"] for p in parts]),dtype=torch.float32)
                if not torch.equal(t[:,B.CENTER],extra[-1][1]):raise ValueError("target")
                d["aux"][6+j]=t
        d[fold]=pieces[:6]+extra+pieces[6:]
    d["dev"]=[(x[:192],y[:192]) for x,y in d["dev"]]
    return d


def register(tag,mode,d,h,k,depth,b):
    count=b*10//16
    if tag in D.RULES:
        return D.Dual(mode,d,tag,h,k,depth),lambda m,x,y:D.loss(m,x,y,count)
    if tag in T.RULES:
        return T.Receiver(mode,d,tag,h,k,depth),lambda m,x,y:T.loss(m,x,y,count)
    if tag not in compare.NEURAL:raise ValueError(tag)
    compare.N=count
    compare.LINKS=b*6//16
    compare.CROSSED=b//4
    model=compare.build(tag,mode,d,h,k,depth)
    _,cost=compare.tasks(tag,d)
    if cost is None:raise ValueError("not a dense method")
    return model,lambda m,x,y:cost(m,x,y)


@torch.no_grad()
def diagnostics(m,hist):
    result={}
    if not isinstance(m,T.Receiver) or m.variant=="Full":return result
    for name,(x,y)in hist.items():
        z,s=norm(x)
        a,b,c,v,r=map(torch.cat,zip(*(m.actions(t) for t in z.split(96))))
        before=(a[:,m.central]*s).double()
        update=(b[:,m.central]*s).double()
        risk=lambda u:rms(y.double()-u).flatten().numpy()
        w,old,now,flip=map(risk,[0.,before,before+update,before-update])
        value=old-now
        diff=rms(update).flatten().numpy()
        def pearson(a,b):
            if a.std()<1.e-13 or b.std()<1.e-13:return None
            return float(np.corrcoef(a,b)[0,1])
        u=offset.gain(y.double().numpy(),before.numpy())
        err=rms(c*s).flatten()
        ref=rms((v+c)*s).flatten()
        result[name]=dict(prefix=u,final=100.*(1.-now.mean()/w.mean()),
            reversed=100.*(1.-flip.mean()/w.mean()),
            added=100.*value.mean()/w.mean(),win=float((value>0.).mean()),
            strength=100.*diff.mean()/w.mean(),
            external=100.*(1.-float(err.mean()/ref.mean())),
            corr=pearson(diff,value),
            corr_ext=pearson(err.numpy(),value))
    return result


def train(tag,mode,d,hist,profile,seed,steps=2304,b=128,h=112,k=24,depth=3):
    F.seedall(seed)
    tic=time.perf_counter()
    m,loss=register(tag,mode,d,h,k,depth,b)
    (z,y,_),counts=F.bundle(S.rows(d),seed,tag)
    opt=torch.optim.AdamW(m.parameters(),lr=.00165,weight_decay=.001)
    gen=torch.Generator().manual_seed(491+seed)
    best=-np.inf
    trace=[]
    def result():
        return dict(score=dict(zip(hist,broad.evaluate(m,list(hist.values())))),
                    profile=profile(m),changes=diagnostics(m,hist))
    for i in range(1,steps+1):
        ids=S.draw(counts,b,gen,6)
        opt.zero_grad(set_to_none=True)
        cost=loss(m,z.index_select(0,ids),y.index_select(0,ids))
        cost.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        lr=.00021+.00144*(.5+.5*np.cos(np.pi*max(0.,(i-512)/max(1,steps-512))))
        for group in opt.param_groups:group["lr"]=lr
        opt.step()
        if i in (64,256,1024,steps)or i%384==0:
            m.eval()
            gain=broad.evaluate(m,d["dev"])
            if not np.isfinite(gain).all():raise ValueError("nonfinite")
            if np.mean(gain)>best:
                saved=F.state(m)
                best=np.mean(gain)
                chosen=i
            trace.append([i,round(time.perf_counter()-tic,2),gain])
            print(tag,i,trace[-1][1],round(np.mean(gain),2),np.round(gain[6:10],2),flush=True)
            m.train()
    m.eval()
    total=time.perf_counter()-tic
    fixed=result()
    m.load_state_dict(saved)
    selected=fixed if chosen==steps else result()
    for key,rec in (("fixed",fixed),("selected",selected)):
        print(mode,tag,seed,key,steps if key=="fixed"else chosen,
              np.round(list(rec["score"].values()),2),flush=True)
    return dict(method=tag,mode=mode,curve=trace,choice=chosen,seed=seed,dev=best,duration=total,
                params=sum(p.numel() for p in m.parameters() if p.requires_grad),
                spec=[steps,b,h,k,depth],terminal=fixed,selected=selected)


def run(sim,cross,out,mode,tags,seeds,steps=2304,b=128,h=112,k=24,depth=3):
    torch.set_num_threads(1)
    d=compact(sim,cross,mode)
    hist=screen.history(sim,mode)
    truth=diagnose.load(sim)
    profile=lambda m:diagnose.historical(m,hist,truth,mode)
    with out.open("x",encoding="utf8")as f:
        for j,seed in enumerate(seeds):
            for tag in tags[::(-1)**j]:
                r=train(tag,mode,d,hist,profile,seed,steps,b,h,k,depth)
                f.write(json.dumps(r,allow_nan=False)+"\n")
                f.flush()


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),sys.argv[4],sys.argv[5].split(","),
        list(map(int,sys.argv[6].split(","))),*map(int,sys.argv[7:]))
