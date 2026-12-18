"""Predict H7 using source pairs only. Hold the Shear source pair fixed before scoring."""
from pathlib import Path
import json
import sys
import time
import torch
import numpy as np
from evolve import panel,controls,assess
from phase import assess as phase
from candidate import query as prior,score as h6,posterior,fit,paired
from . import model,physical


TASKS=panel.TASKS+("Shear",)
CPU=prior.CPU+physical.ARMS
HISTORY=h6.BASES+h6.POST
PAST=tuple(a for a in prior.HISTORY if a not in CPU)
PREFIX=("Mixed","Real")
CURRENT=tuple(p+a for p in PREFIX for a in model.ARMS)
EXTRA=tuple(p+"ScopeUpdated" for p in PREFIX)
DEPLOYED=HISTORY+physical.ARMS+CURRENT
ALL=DEPLOYED+EXTRA


def read(b,t):
    x,mu,sd,pin=prior.read(b/"queries",t)
    if t=="Shear":
        expected="45a1cc0387798dd833253204f787b347846405a6e6c88ef4485e716705eef06e"
    else:
        expected=json.loads((b/"queries"/"manifest.json").read_bytes())[t+".test.npz"][1]
    if expected!=pin:
        raise ValueError("query pin "+t)
    return x,mu,sd,pin


def save(base,t,s,data,fold,pin,meta):
    if set(data)!=(set(CPU) if s=="cpu" else set(ALL)-set(CPU)):
        raise ValueError("missing predictions")
    prior.save(base/"pred",t,s,data,dict(fold=fold,pin=pin,weights=meta,
                program=panel.sha(__file__),physical=panel.sha(physical.__file__)))


def analytic(b):
    torch.set_num_threads(1)
    for t in TASKS:
        q,mu,sd,pin=read(b,t)
        fold=t if t!="Shear" else "RB"
        x,y,vx,vy,*_=panel.fetch(b/"queries",fold)
        preds,_=controls.predict(x,y,vx,vy,q,panel.MASK)
        for fn in (assess.physics,phase.candidates):
            preds.update(fn(q)[0])
        for name,k in prior.old.BANK.items():
            preds[name]=prior.bank.predict(q,k)[0]
        preds["Hold"]=np.repeat(preds["Trace"].mean(1,keepdims=True),2,axis=1)
        preds.update(prior.physics.predict(q))
        preds.update(physical.predict(q))
        save(b,t,"cpu",{a:preds[a]*sd+mu for a in CPU},fold,pin,{})
        print(t,len(CPU),flush=True)


def groups(b):
    for arm in PAST:
        builder,folder=prior.history(arm)
        yield "",arm,folder,builder,"early"
    for prefix,arms,folder,f,version in (
        ("New",fit.ARMS,"candidate6/models",fit.build,"early"),
        ("Plus",paired.ARMS,"candidate6/paired",fit.build,"mixed"),
        ("Post",posterior.ARMS,"candidate6/post",posterior.build,"mixed"),
        ("Mixed",model.ARMS,b/"mixed",model.build,"mixed"),
        ("Real",model.ARMS,b/"real",model.build,"real")):
        for arm in arms:
            yield prefix,arm,Path(folder),f,version


def pins(b,fold):
    *_,src=panel.fetch(b/"queries",fold)
    real={k:v for k,v in src.items() if ".test." not in k}
    older={}
    for key in real:
        other=Path("latent5/public")/key
        with np.load(other) as x,np.load(b/"queries"/key) as y:
            if set(x.files)!=set(y.files) or any(x[k].dtype!=y[k].dtype or
                    not np.array_equal(x[k],y[k]) for k in x.files):
                raise ValueError("incompatible historical inputs")
        older[key]=panel.sha(other)
    return dict(real=real,mixed={**real,"pairs.npz":panel.sha(b/"pairs.npz")},early=older)


@torch.no_grad()
def predict(base,s):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if s not in panel.SEEDS or torch.cuda.device_count()!=1:
        raise ValueError(s)
    for fold in panel.TASKS:
        tasks=(fold,"Shear") if fold=="RB" else (fold,)
        inputs={t:read(base,t) for t in tasks}
        source=pins(base,fold)
        x=torch.as_tensor(np.concatenate([inputs[t][0] for t in tasks]),device="cuda")
        ledger={}
        rows={t:{} for t in tasks}
        def store(name,out):
            z=out.cpu().numpy().astype(float)
            for j,t in enumerate(tasks):
                _,mu,sd,_=inputs[t]
                rows[t][name]=z[j*64:(j+1)*64]*sd+mu
        for p,a,folder,builder,v in groups(base):
            name=p+a
            path=folder/f"{fold}.{a}.{s}.pt"
            info=json.loads(path.with_suffix(".json").read_bytes())
            if (panel.sha(path)!=info["sha256"] or info["inputs"]!=source[v] or
                (info["arm"],info["seed"],info["task"])!=(a,s,fold) or
                "A800" not in info["device"] or info["batch"]!=64 or len(info["checks"])!=8 or
                not 0<info["seconds"]<=info["cap_seconds"]==12):
                raise ValueError(path)
            if p in PREFIX and (info["code"]["scope"]!=panel.sha(model.__file__)
                    or info["code"]["subspace.modes"]!=panel.sha(model.modes.__file__)):
                raise ValueError("training code changed")
            m=builder(a,panel.MASK)
            m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            m=m.cuda().eval()
            if p in PREFIX and a=="Scope":
                store(name+"Updated",m(x))
            if p and not info["selected_step"]:
                torch.manual_seed(s)
                m=builder(a,panel.MASK).cuda().eval()
            if p in PREFIX:
                m(x)
            torch.cuda.synchronize()
            t0=time.perf_counter()
            out=m(x)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-t0
            store(name,out)
            ledger[name]={k:info[k] for k in ("seed","steps","seconds","best_step","params",
                            "sha256","attempted_seconds","selected_step","wall_with_zero") if k in info}
            ledger[name].update(query_seconds=elapsed,n_query=len(x),arm=a)
            if p in PREFIX:
                ledger[name].update(zero=info["validation"][0],updated=info["best_updated_joint"])
        for t in tasks:
            save(base,t,s,rows[t],fold,inputs[t][-1],ledger)
            print(t,s,len(rows[t]),flush=True)
    print("complete",s,flush=True)


if __name__=="__main__":
    base=Path(sys.argv[1])
    if sys.argv[2]=="cpu":
        analytic(base)
    else:
        predict(base,int(sys.argv[2]))
