"""Produce the full H9 inventory from exterior readings only."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from evolve import panel
from subspace import predict as h7,local
from pathway import infer as h8
from . import model,train,relay,inverse,analytic as drift

TASKS=panel.TASKS+("Maze",)
HISTORY=h8.DEPLOYED
CPU=h8.CPU+drift.ARMS
GROUPS={"Spec":("spectral",model),"Grid":("relay",relay),"Inverse":("source",inverse)}
CURRENT=tuple(p+a for p,(_,eng) in GROUPS.items() for a in eng.ARMS)
PRIMARY=tuple(p+"Flow" for p in GROUPS)
EXTRA=tuple(p+q for p,(_,eng) in GROUPS.items() for q in ("FlowUpdated",)+tuple("Fix"+k for k in eng.CHECKS))
DEPLOYED=HISTORY+drift.ARMS+CURRENT
ALL=DEPLOYED+EXTRA
if len(ALL)!=186 or len(set(DEPLOYED))!=169 or len(set(ALL))!=len(ALL):
    raise ValueError("duplicate arm")
WINDOWS={r["task"]:r for r in json.loads(Path(__file__).with_name("windows.json").read_bytes())}


def read(b,t):
    x,mu,sd,pin=h7.prior.read(b/"queries",t)
    if pin!=WINDOWS[t]["public_sha"]:
        raise ValueError(t)
    return x,mu,sd,pin


def save(b,t,slot,rows,meta):
    if set(rows)!=(set(CPU) if slot=="cpu" else set(ALL)-set(CPU)):
        raise ValueError("unexpected arm inventory")
    meta.update(program=panel.sha(__file__),geometry=panel.sha(drift.__file__))
    h7.prior.save(b/"pred",t,slot,rows,meta)


def fold_for(t):
    return "Acoustic" if t=="Maze" else t


def analytic(b):
    torch.set_num_threads(1)
    for t in TASKS:
        q,mu,sd,pin=read(b,t)
        fold=fold_for(t)
        x,y,vx,vy,*_=panel.fetch(b/"queries",fold)
        preds,_=h7.controls.predict(x,y,vx,vy,q,panel.MASK)
        for fn in (h7.assess.physics,h7.phase.candidates):
            preds.update(fn(q)[0])
        for name,k in h7.prior.old.BANK.items():
            preds[name]=h7.prior.bank.predict(q,k)[0]
        preds["Hold"]=np.repeat(preds["Trace"].mean(1,keepdims=True),2,axis=1)
        for mod in (h7.prior.physics,h7.physical,h8.cone,drift):
            preds.update(mod.predict(q))
        save(b,t,"cpu",{a:preds[a]*sd+mu for a in CPU},dict(fold=fold,pin=pin,weights={}))
        print(t,len(CPU),flush=True)


def groups(b):
    yield from h8.groups(Path("path8"))
    for p,(directory,eng) in GROUPS.items():
        for a in eng.ARMS:
            yield p,a,b/directory,eng.build,"real" if directory=="source" else "mixed"


@torch.no_grad()
def predict(base,s):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if s not in panel.SEEDS or torch.cuda.device_count()!=1:
        raise ValueError(s)
    for fold in panel.TASKS:
        tasks=tuple(t for t in TASKS if fold_for(t)==fold)
        inputs={t:read(base,t) for t in tasks}
        pins=h7.pins(base,fold)
        x=torch.as_tensor(np.concatenate([inputs[t][0] for t in tasks]),device="cuda")
        ledger={}
        quality={}
        rows={t:{} for t in tasks}
        def store(name,out):
            z=out.cpu().numpy().astype(float)
            for j,t in enumerate(tasks):
                _,mu,sd,_=inputs[t]
                if name in rows[t]:
                    raise ValueError("duplicate "+name)
                rows[t][name]=z[j*64:(j+1)*64]*sd+mu
        for p,a,folder,builder,v in groups(base):
            name=p+a
            fresh=name in CURRENT
            path=folder/f"{fold}.{a}.{s}.pt"
            info=json.loads(path.with_suffix(".json").read_bytes())
            if (panel.sha(path)!=info["sha256"] or info["inputs"]!=pins[v]
                or (info["arm"],info["seed"],info["task"])!=(a,s,fold)
                or "A800" not in info["device"] or info["batch"]!=64 or len(info["checks"])!=8
                or not 0<info["seconds"]<=info["cap_seconds"]==12):
                raise ValueError(path)
            if fresh:
                eng=GROUPS[p][1]
                if (info["code"][eng.__name__]!=panel.sha(eng.__file__) or
                    info["code"]["train9"]!=panel.sha(train.__file__)):
                    raise ValueError("changed code "+name)
            m=builder(a,panel.MASK)
            m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            m=m.cuda().eval()
            if name in PRIMARY:
                store(name+"Updated",m(x))
            if p and not info["selected_step"]:
                torch.manual_seed(s)
                m=builder(a,panel.MASK).cuda().eval()
            if fresh:
                m(x)
            torch.cuda.synchronize()
            start=time.perf_counter()
            y=m(x)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            store(name,y)
            if name in PRIMARY:
                z=x.flatten(2).index_select(2,m.ids)
                probe,observed,confidence,_,_,_=m.transport(z,inspect=True)
                err=(probe-observed).square().sum((1,2))
                target=observed.square().sum((1,2))
                ratio=err/target.clamp_min(1.e-9)
                # Normalize to physical units to audit the exterior forecast vs zero motion.
                sq=z.diff(dim=1)[:,:2].square().mean((1,2)).clamp_min(1.e-9)
                quality[name]=torch.stack((err*sq,target*sq,confidence.mean(1),ratio),1).cpu().numpy()
                for edit in eng.CHECKS:
                    m.arm=edit
                    store(p+"Fix"+edit,m(x))
            ledger[name]={k:info[k] for k in ("seed","steps","seconds","best_step","params",
                "sha256","attempted_seconds","selected_step","wall_with_zero") if k in info}
            ledger[name].update(query_seconds=elapsed,n_query=len(x),arm=a)
            if fresh:
                ledger[name].update(zero=info["validation"][0],updated=info["best_updated_joint"])
        for t in tasks:
            j=tasks.index(t)
            sd=inputs[t][2].reshape(64,1)
            exterior={a:(v[j*64:(j+1)*64]*np.hstack((sd**2,sd**2,np.ones((64,2))))).tolist()
                      for a,v in quality.items()}
            if not np.isfinite(list(exterior.values())).all():
                raise ValueError("invalid exterior diagnostics")
            save(base,t,s,rows[t],dict(fold=fold,pin=inputs[t][-1],weights=ledger,exterior=exterior))
            print(t,s,len(rows[t]),flush=True)
    print("complete",s,flush=True)


if __name__=="__main__":
    b=Path(sys.argv[1])
    if sys.argv[2]=="cpu":
        analytic(b)
    else:
        predict(b,int(sys.argv[2]))
