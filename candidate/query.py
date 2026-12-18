"""Freeze all predictions in physical units without access to test responses."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from evolve import panel, controls, assess
from phase import assess as phase
from latent import predict as old, signed, bank, fit as original, common
from . import fit, paired, ensemble, physics


TASKS = panel.TASKS+("Gray","Active")
HISTORY = old.ARMS + signed.NAMES
CPU = old.CPU + physics.ARMS + ("Hold",)
PRIMARY = tuple("New"+a for a in fit.ARMS)
PAIRED = tuple("Plus"+a for a in paired.ARMS)
EXTRA = tuple(prefix+a+suffix for prefix in ("New","Plus") for a in ensemble.ARMS
              for suffix in ("Updated","Initial"))
ALL = HISTORY + physics.ARMS + ("Hold",) + PRIMARY + PAIRED + EXTRA


def read(public,task):
    f = public/(task+".test.npz")
    with np.load(f,allow_pickle=False) as z:
        if z.files!=["readings"]:
            raise ValueError("query contains labels")
        w=z["readings"].astype(float)
    if w.shape!=((26 if task=="Active" else 64),5,15) or not np.isfinite(w).all():
        raise ValueError(task)
    mu=w[:,-1:].mean(2,keepdims=True)
    sd=np.sqrt(((w-mu)**2).mean((1,2),keepdims=True)).clip(1e-8)
    q=np.zeros((len(w),5,20,20),np.float32)
    q[:,:,panel.MASK]=(w-mu)/sd
    return q,mu,sd,panel.sha(f)


def save(root,task,slot,rows,metadata):
    root.mkdir(exist_ok=True,parents=True)
    f=root/f"{task}.{slot}.npz"
    if not all(np.isfinite(z).all() for z in rows.values()):
        raise ValueError("nonfinite predictions")
    with f.open("xb") as stream:
        np.savez_compressed(stream,**rows)
    metadata.update(sha=panel.sha(f),driver=panel.sha(__file__),task=task,slot=slot)
    with f.with_suffix(".json").open("x") as stream:
        json.dump(metadata,stream)


def analytic(base):
    torch.set_num_threads(1)
    for task in TASKS:
        q,mu,sd,pin=read(base/"public",task)
        fold=task if task in panel.TASKS else "RB"
        x,y,vx,vy,*_=panel.fetch(base/"public",fold)
        pred,meta=controls.predict(x,y,vx,vy,q,panel.MASK)
        for fn in (assess.physics,phase.candidates):
            pred.update(fn(q)[0])
        for a,mode in old.BANK.items():
            pred[a]=bank.predict(q,mode)[0]
        pred["Hold"]=np.repeat(pred["Trace"].mean(1,keepdims=True),2,axis=1)
        pred.update(physics.predict(q))
        save(base/"pred",task,"cpu",{a:pred[a]*sd+mu for a in CPU},
             dict(pin=pin,fold=fold,physics=panel.sha(physics.__file__)))
        print(task,"analytic",len(CPU),flush=True)


def history(arm):
    if arm in signed.NAMES:
        return signed.build,Path("signed4/models")
    return (common.build if arm in old.SECOND else original.build),Path("latent3/models")


@torch.no_grad()
def query(base,slot):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if slot not in panel.SEEDS or torch.cuda.device_count()!=1:
        raise ValueError(slot)
    groups=[("",tuple(a for a in HISTORY if a not in CPU)),("New",fit.ARMS),("Plus",paired.ARMS)]
    for fold in panel.TASKS:
        tasks=(fold,"Gray","Active") if fold=="RB" else (fold,)
        rows={t:{} for t in tasks}
        loads={t:read(base/"public",t) for t in tasks}
        x=torch.as_tensor(np.concatenate([loads[t][0] for t in tasks]),device="cuda")
        *_,pins=panel.fetch(base/"public",fold)
        source={k:v for k,v in pins.items() if ".test." not in k}
        prev = Path("latent5/public")
        original_inputs = {}
        for k in source:
            with np.load(prev/k) as a, np.load(base/"public"/k) as b:
                if set(a.files)!=set(b.files) or any(a[i].dtype!=b[i].dtype or
                        not np.array_equal(a[i], b[i]) for i in a.files):
                    raise ValueError("changed development arrays "+k)
            original_inputs[k]=panel.sha(prev/k)
        ledger={}
        def apply(name,model,store):
            model=model.cuda().eval()
            if store:
                samples,weights=model.distribution(x)
                a=weights.cpu().numpy().astype(float)
                a/=a.sum(1,keepdims=True)
                b=samples.cpu().numpy().astype(float)
                values=(a[:,:,None,None]*b).sum(1)
            else:
                values=model(x).cpu().numpy().astype(float)
            i=0
            for t in tasks:
                _,mu,sd,_=loads[t]
                s=slice(i,i+len(mu))
                rows[t][name]=values[s]*sd+mu
                if store:
                    rows[t][name+"_w"]=a[s]
                    rows[t][name+"_p"]=b[s]*sd[:,None]+mu[:,None]
                i+=len(mu)
        for prefix,arms in groups:
            for arm in arms:
                name=prefix+arm
                key=f"{fold}.{arm}.{slot}"
                if prefix:
                    builder=fit.build
                    folder=base/("paired" if prefix=="Plus" else "models")
                else:
                    builder,folder=history(arm)
                path=folder/(key+".pt")
                m=json.loads((folder/(key+".json")).read_bytes())
                expected=(source if prefix=="Plus" else original_inputs).copy()
                if prefix=="Plus":
                    expected["pairs.npz"]=panel.sha(base/"pairs.npz")
                if (panel.sha(path)!=m["sha256"] or m["inputs"]!=expected or
                    (m["arm"],m["seed"],m["task"])!=(arm,slot,fold) or "A800" not in m["device"] or
                    not 0<m["seconds"]<=m["cap_seconds"]==12 or len(m["checks"])!=8 or m["batch"]!=64):
                    raise ValueError("invalid receipt "+name+" "+key)
                ledger[name]={k:m[k] for k in ("arm","seed","steps","best_step","sha256","seconds","attempted_seconds","params")}
                trained=builder(arm,panel.MASK)
                trained.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                if prefix:
                    ledger[name].update(selected_step=m["selected_step"],wall=m["wall_with_zero"],
                                        zero=m["validation"][0],updated=m["best_updated_joint"])
                    torch.manual_seed(slot)
                    zero=builder(arm,panel.MASK)
                    if arm in ensemble.ARMS:
                        apply(name+"Updated",trained,True)
                        apply(name+"Initial",zero,True)
                        for t in tasks:
                            rows[t][name]=rows[t][name+("Updated" if m["selected_step"] else "Initial")]
                    else:
                        apply(name,trained if m["selected_step"] else zero,False)
                else:
                    apply(name,trained,False)
        for t in tasks:
            save(base/"pred",t,slot,rows[t],dict(pin=loads[t][-1],fold=fold,weights=ledger))
            print("predicted",t,slot,len(rows[t]),flush=True)
    print("complete",slot,flush=True)


if __name__=="__main__":
    if sys.argv[2]=="cpu":
        analytic(Path(sys.argv[1]))
    else:
        query(Path(sys.argv[1]),int(sys.argv[2]))
