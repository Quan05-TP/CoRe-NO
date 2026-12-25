"""Paired development study. Each row alone is one input at inference."""
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from escape30 import budget
from reach33 import study as S,contrast
from aperture32 import gaussian as G, data as D
from . import continuation as C

SEEDS=(344047,344083,344099)
CASES=("Layer","Gauss","path","eddy","periodic")
PILOT=("Joint","Direct","Regress","NoAngle","H31SymWide","H31LiftNative","H31March",
       "Independent","Scramble","NoPart","Unlinked","Native","Fast","NoPolarity",
       "Static","Standing","Tied","Prior33","Transport33","NoPrior")


def data(folder,root,older,device="cuda",profile="Extended"):
    a,b,c=S.source(root,older,device)
    if profile=="Initial":return [a,b,c]
    def load(key):
        with np.load(folder/(key+"Study.npz"))as d:
            return torch.tensor(d["values"],device=device)
    u,v=load("Layer"),load("Gauss")
    d=torch.stack([u,v],1).flatten(0,1)
    a=torch.cat((d,a[::4],a[1::4]))
    del d,u,v
    if profile=="Extended":
        p=load("path")
        b=torch.cat((b,p[:len(b)]))
        c=torch.cat((c,load("eddy")[:24576]))
        a=torch.cat((a,load("periodic")[:20480]))
    else:assert profile=="Pressure"
    assert all(z.shape[1:]==(4,235)and torch.isfinite(z).all()for z in (a,b,c))
    return [a,b,c]


def tests(folder,root,older):
    yield from (v for v in S.tests(root,older)if v[0]in ("Released","Check"))
    for k in CASES:
        with np.load(folder/(k+"Check.npz"))as z:
            q=z["values"].reshape(-1,235)
        yield "Extra",k,(q[:,:75],q[:,75+D.I.CORE]),np.arange(len(q))//4


def fit(k,bank,seed,steps=8192,batch=32,cap=36.,quantum=256,lr=.00041):
    args=dict(steps=steps,batch=batch,cap=cap,quantum=quantum,lr=lr)
    from . import subspace as Z
    if k in Z.NAMES:
        return budget.fit(lambda:Z.Reader(k,bank),Z.loss,bank,seed,limit=cap,
               fixed=steps,batch=batch,quantum=quantum,maximum=steps*8,lr=lr)
    if k not in C.TYPES:
        return S.fit(k.removesuffix("33"),bank,seed,**args)
    return budget.fit(lambda:C.Reader(k,bank),C.loss,bank,seed,limit=cap,
            fixed=steps,batch=batch,quantum=quantum,maximum=steps*8,lr=lr)


def restore(k):
    from . import subspace as Z
    if k in Z.NAMES:return Z.Reader(k)
    if k in C.TYPES:return C.Reader(k)
    return contrast.reader(k.removesuffix("33"))


@torch.no_grad()
def read(net,x,batch=512,device="cuda"):
    net.eval()
    p=torch.cat([net(t)[0] for t in torch.as_tensor(x,device=device).split(batch)])
    p=(p/40.).cpu().numpy()
    assert p.shape==(len(x),160) and np.isfinite(p).all()
    return p


def run(folder,root,older,dest,arms=PILOT,seeds=SEEDS[:1],profile="Extended",**opts):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    dest.mkdir(exist_ok=True,parents=True)
    bank=data(folder,root,older,profile=profile)
    test=list(tests(folder,root,older))
    sizes=[len(v) for v in bank]
    x=np.concatenate([z for _,_,(z,y),g in test])
    ptr=np.cumsum([0]+[len(g)for _,_,t,g in test])
    print("bank",sizes,"test",len(x),flush=True)
    for seed in seeds:
        for k in arms:
            name=k+"_"+str(seed)
            path=dest/(name+".csv")
            if path.exists():continue
            print("train",name,opts,flush=True)
            from .progress import train
            net,meta,states=train(fit,k,bank,seed,**opts)
            rows=[]
            answers={}
            for b,state in states.items():
                net.load_state_dict(state)
                p=read(net,x)
                for j,(split,key,(z,y),g)in enumerate(test):
                    pred=p[ptr[j]:ptr[j+1],D.I.CORE]
                    if split=="Released":answers[b+split+key]=p[ptr[j]:ptr[j+1]]
                    else:answers[b+split+key]=pred
                    rows.append(dict(model=k,seed=seed,split=split,panel=key,budget=b,
                              steps=meta["used"][b][0],seconds=meta["used"][b][1],**G.stats(y,pred)))
                print("eval",name,b,*[round(float(r["skill"]),2) for r in rows[-len(test):]
                      if r["split"]in ("Released","Extra")],flush=True)
            meta.update(profile=profile,size=sizes)
            (dest/(name+".json")).write_text(json.dumps(meta,indent=1)+"\n")
            torch.save(dict(states=states,meta=meta),dest/(name+".pt"))
            np.savez(dest/(name+".npz"),**answers)
            G.save(path,rows)
            del net,states,state
            torch.cuda.empty_cache()
