"""Historical probes on the signed conditional propagation decision."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch
from observatory.h15 import fit as F
from observatory.h22 import supply as S,screen,broad,diagnose
from . import decide as G,bench as C

def train(tag,mode,d,hist,profile,seed,steps=2304,b=128,h=112,k=24,depth=3):
    F.seedall(seed)
    tic=time.perf_counter()
    m=G.Decision(mode,d,tag,h,k,depth)
    loss=lambda m,x,y:G.loss(m,x,y,b*10//16)
    z,y,counts=C.bundle(S.rows(d))
    if hasattr(m,"energy"):print(tag,"evidence",np.round(m.energy.numpy(),3).T,flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=.00165,weight_decay=.001)
    gen=torch.Generator().manual_seed(491+seed)
    best=-np.inf
    trace=[]
    def result():
        return dict(score=dict(zip(hist,broad.evaluate(m,list(hist.values())))),
                    profile=profile(m),changes={},energy=m.energy.tolist() if hasattr(m,"energy")else None)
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
    d=C.common(sim,cross,mode)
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
