"""Evaluate the supplemental prior and frozen-network interventions before scoring."""
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
from evolve import panel
from candidate import query
from . import predict,model,local


DEPLOYED=tuple("Local"+a for a in local.ARMS)
EDIT=("Blind","TimeOnly","SpaceOnly","Shuffle")
PROBES=tuple(p+"Test"+a for p in ("Mixed","Real","Local") for a in EDIT)
ALL=DEPLOYED+("LocalScopeUpdated",)+PROBES


@torch.no_grad()
def run(b,s):
    if s not in panel.SEEDS or torch.cuda.device_count()!=1:
        raise ValueError(s)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for fold in panel.TASKS:
        tasks=(fold,"Shear") if fold=="RB" else (fold,)
        inputs={t:predict.read(b,t) for t in tasks}
        source=predict.pins(b,fold)
        x=torch.as_tensor(np.concatenate([inputs[t][0] for t in tasks]),device="cuda")
        ledger={}
        rows={t:{} for t in tasks}
        def store(name,out):
            z=out.cpu().numpy().astype(float)
            for j,t in enumerate(tasks):
                _,mu,sd,_=inputs[t]
                rows[t][name]=z[j*64:(j+1)*64]*sd+mu
        for p in ("Local","Mixed","Real"):
            for a in (local.ARMS if p=="Local" else ("Scope",)):
                name=p+a
                path=b/p.lower()/f"{fold}.{a}.{s}.pt"
                r=json.loads(path.with_suffix(".json").read_bytes())
                if (r["sha256"]!=panel.sha(path) or (r["arm"],r["task"],r["seed"])!=(a,fold,s)
                    or r["inputs"]!=source["real" if p=="Real" else "mixed"]
                    or not 0<r["seconds"]<=r["cap_seconds"]==12 or "A800" not in r["device"]
                    or len(r["checks"])!=8 or r["batch"]!=64):
                    raise ValueError(path)
                if p=="Local" and (panel.sha(local.__file__)!=r["code"]["local"] or
                        r["code"]["subspace.model"]!=panel.sha(model.__file__)):
                    raise ValueError("changed prior")
                builder=local.build if p=="Local" else model.build
                m=builder(a,panel.MASK)
                m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                m=m.cuda().eval()
                if name=="LocalScope":
                    store(name+"Updated",m(x))
                if not r["selected_step"]:
                    torch.manual_seed(s)
                    m=builder(a,panel.MASK).cuda().eval()
                m(x)
                torch.cuda.synchronize()
                start=time.perf_counter()
                result=m(x)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                store(name,result)
                if p=="Local":
                    ledger[name]={k:r[k] for k in ("seed","steps","seconds","best_step","params",
                        "sha256","attempted_seconds","selected_step","wall_with_zero","arm")}
                    ledger[name].update(query_seconds=elapsed,n_query=len(x),
                                        zero=r["validation"][0],updated=r["best_updated_joint"])
                else:
                    for t in tasks:
                        with np.load(b/"pred"/f"{t}.{s}.npz") as z:
                            np.testing.assert_allclose(rows[t].pop(name),z[name],rtol=1.e-6,atol=1.e-9)
                if a=="Scope":
                    for arm in EDIT:
                        m.arm=arm
                        store(p+"Test"+arm,m(x))
        for t in tasks:
            if set(rows[t])!=set(ALL):
                raise ValueError("inventory")
            query.save(b/"plus",t,s,rows[t],dict(fold=fold,pin=inputs[t][-1],weights=ledger,
                           program=panel.sha(__file__)))
            print(t,s,len(rows[t]),flush=True)
    print("complete",s,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]))
