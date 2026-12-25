"""Matched histories, update counts and wall clocks for 67 plus 8 sensors."""
import json,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from aperture32 import data as D, gaussian as G, train as R
from escape30 import budget
from . import innovation as I, widths

SEEDS=(330409,330467,330479)
COMMON=("H31SymWide","H31LiftNative","H31DynamicCouple","H31March",
        "H31PastWideDirect","Regress")


def source(root,older,device="cuda",full=True):
    def load(path):
        with np.load(path)as d:
            return torch.tensor(d["values"][...,np.r_[D.FIXED,333:493]],device=device)
    a=load(root/"LayerStudy.npz")
    b=load(root/"GaussStudy.npz")
    x=torch.stack([a,b],1).flatten(0,1)
    del a,b
    shot=load(root/"ShotStudy.npz")
    # Common normalization across the shot quartet on simulation
    # training data only. Leave out the eight probed current samples.
    m=shot[:,:,4:16].std(2).mean(1,keepdim=True).clamp_min(.02)
    shot.mul_((.03/m)[:,:,None])
    small=load(older/"flowStudy.npz").swapaxes(-3,-2).reshape(-1,4,235)
    if full:
        wide=load(root/"WidthStudy.npz").swapaxes(-3,-2).reshape(-1,4,235)
        flow=torch.cat([wide,small])
    else:flow=small
    assert all(a.shape[1:]==(4,235) and torch.isfinite(a).all()for a in (x,shot,flow))
    return [x,shot,flow]


def tests(root,older):
    for k,(x,y),g in G.released(older):
        yield "Released",k,(x[:,D.FIXED],y),g
    for split in ("Check","Cal"):
        for k,(x,y),g in G.chunks(older,split):
            yield split,k,(x[:,D.FIXED],y),g
    if (root/"WidthCal.npz").is_file():
        for k,(x,y),g in widths.chunks(root,"Cal"):
            yield "Width",k,(x[:,D.FIXED],y),g


def fit(style,data,seed,steps=8192,batch=32,cap=32.,quantum=256,lr=.00041):
    from . import pencil
    if style in pencil.NAMES:
        return budget.fit(lambda:pencil.Reader(style,data),pencil.loss,data,seed,limit=cap,
                fixed=steps,batch=batch,quantum=quantum,maximum=steps*8,lr=lr)
    if style in COMMON:
        return R.fit(style,data,seed,D.FIXED,steps,batch,cap,quantum,lr)
    return budget.fit(lambda:I.Net(style,data),I.loss,data,seed,limit=cap,
                fixed=steps,batch=batch,quantum=quantum,maximum=steps*8,lr=lr)


@torch.no_grad()
def read(model,v,style):
    model.eval()
    pred=[]
    for x in v.split(512):
        y,q=model(x)
        take=lambda p:p[:,D.I.CORE.tolist()]/40.
        a=take(y)
        if style in COMMON:pred.append(a)
        else:
            prior,fields,scale,nll,conf,norm=q
            pred.append(torch.cat((a,take(prior),scale,nll,conf,norm),1))
    v=torch.cat(pred).cpu().numpy()
    assert np.isfinite(v).all()
    return v


@torch.no_grad()
def assess(model,style,test):
    loc=np.cumsum([0]+[len(g)for split,k,xy,g in test])
    x=np.concatenate([x for split,k,(x,y),g in test])
    assert x.shape==(loc[-1],75)
    p=read(model,torch.as_tensor(x,device="cuda"),style)
    for i,(split,k,(xx,y),g)in enumerate(test):
        v=p[loc[i]:loc[i+1]]
        yield split,k,G.stats(y,v[:,:16]),v


def run(root,older,dest,arms,seeds=SEEDS,full=True,**opts):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    dest.mkdir(exist_ok=True,parents=True)
    data=source(root,older,full=full)
    test=list(tests(root,older))
    print("streams",[len(x)for x in data],"panels",len(test),flush=True)
    for seed in seeds:
        for style in arms:
            key=style+"_"+str(seed)
            target=dest/(key+".csv")
            if target.exists():continue
            print("fit",style,seed,opts,flush=True)
            model,info,states=fit(style,data,seed,**opts)
            rows=[]
            pred={}
            for metric,state in states.items():
                model.load_state_dict(state)
                scores={}
                for split,k,m,q in assess(model,style,test):
                    rows.append(dict(seed=seed,model=style,budget=metric,
                        steps=info["used"][metric][0],seconds=info["used"][metric][1],
                        split=split,panel=k,**m))
                    pred[metric+split+k]=q
                    if split=="Released":scores[k]=round(float(m["skill"]),2)
                print("eval",key,metric,scores,flush=True)
            info.update(dict(size=[len(x)for x in data],full=full))
            (dest/(key+".json")).write_text(json.dumps(info,indent=1)+"\n",encoding="utf8")
            torch.save(dict(states=states,meta=info),dest/(key+".pt"))
            np.savez(dest/(key+".npz"),**pred)
            G.save(target,rows)
            del model,states,state
            torch.cuda.empty_cache()
