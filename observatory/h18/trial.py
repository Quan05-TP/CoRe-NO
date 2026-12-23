"""Paired mechanism rehearsal using historical development data only."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch
from ..h17 import archive,sandbox,matrix
from ..h15 import fit
from . import losses,scout,optim

def expand(root,data,name,device="cuda"):
    data["aux"]={}
    for src in ("chambers","slices"):
        disk=root/src if root.name=="thickgen"else root/"devgen"/src
        if src=="slices"and not disk.exists()and root.name=="thickgen":disk=root.parent/"devgen"/src
        chunks=[]
        for j in range(2):
            for i in range(4):
                with np.load(disk/f"s{i:02d}.{j:04d}.npz")as d:
                    if len(d["y"])!=640:raise ValueError("size")
                    chunks.append(np.column_stack([d[name],d["y"],d["hidden"].reshape(640,-1)]))
        x=torch.as_tensor(np.vstack(chunks),device=device)
        if not torch.equal(x[::2,:8],x[1::2,8:16]):raise ValueError("links")
        data["aux"][len(data["fit"])]=x[:4480,91:]
        data["fit"].append((x[:4480,:75],x[:4480,75:91]))
        data["dev"].append((x[4480:,:75],x[4480:,75:91]))
    return data


def train(root,old,secs,seed,arms):
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for plan in matrix.PLANS:
            data=expand(root,sandbox.parts(old,plan),plan)
            external=archive.load(old,plan)
            for arm in arms:
                label,_,v=arm.partition("+")
                fit.seedall(seed)
                torch.cuda.empty_cache()
                start=time.monotonic()
                model=scout.make(plan,label,data).cuda()
                dense=label.startswith(("Pencil.","Advance.","Triad.","Direct.","Path.","Flow.","Refract."))
                rows=losses.dense_rows(data,2)if dense else data["fit"]
                def objective(model,z,y):return losses.learn(model,z,y,64,64,v or "Aligned")
                rec,_,_=optim.train(model,rows,data["dev"],seed,arm,cap=secs,base=fit.elapsed(start),
                    batch=320,limit=100000,formal=True,anneal=True,warm_lr=.00135,fixed_steps=512,
                    npaired=2,objective=objective if dense else None)
                results={k:scout.score(model,*z)for k,z in external.items()}
                scores=min(rec["checks"],key=lambda r:r[2])[3]
                print(json.dumps(dict(plan=plan,model=arm,seed=seed,steps=rec["steps"],
                    chosen=rec["chosen"],results=results,dev=rec["dev"],new=scores[-2:])),flush=True)
                del model,rec,rows
if __name__=="__main__":train(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),
                               int(sys.argv[4]),sys.argv[5:])
