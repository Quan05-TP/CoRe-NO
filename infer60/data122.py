"""Build transferable policy features from old studies only."""
from pathlib import Path
import time,sys,numpy as np,torch
from . import dev121 as tasks,evidence122 as e
from .registry import ar,save,table

SIM=("Alfven","Plate","Cattaneo","ZK","Exchange","Internal")
REAL=("Thermal","Scatter","Elastic")
CHALLENGE=("Drop","Vortex","Arena")
TRAIN=SIM+REAL
ALL=TRAIN+CHALLENGE
ROOT="evidence122a"


def loc(folder,n,g,i):return folder/f"{n}_{g}_{i}.npz"


def get(home,n,g,i,root=ROOT):
    f=loc(home/root,n,g,i)
    note=ar.get(f.with_suffix(".json"))
    assert [n,g,i]==note["identity"]and n in ALL
    return {k:torch.from_numpy(v)for k,v in ar.load(f,note["sha"]).items()}


@torch.no_grad()
def run(home,root,i,total):
    torch.set_num_threads(1)
    start=time.time()
    for j,(n,g,args,dc,y)in enumerate(tasks.d.setup(home)):
        if j%total!=i:continue
        assert n in ALL
        x,_,linear,front,_,spec=args
        kern,detail=tasks.d.tensors(home/"spectral102a"/f"{n}{g}.npz","pred","diag")
        unit=x[1][:,20:]
        view=tasks.m.license(*tasks.old.load(home,n,g),unit,g)
        for slot in range(8):
            f=loc(root,n,g,slot)
            if f.with_suffix(".json").exists():
                assert ar.stamp(f)==ar.get(f.with_suffix(".json"))["sha"]
                continue
            a=tasks.ref.read(home/"prior119a",n,g,slot)
            r=e.evidence(x,g,linear,front,spec,kern,detail,a,view)
            if j==0 and slot==0:
                trial,meta=e.join(r,a[:,20:])
                torch.testing.assert_close(trial[...,0,:],trial[...,-2,:])
                print("shapes",{k:list(v.shape)for k,v in r.items()},flush=True)
            r["y"]=e.ctr(y.double())
            r["history"]=a[:,20:].double()
            sha=save(f,**{k:v.numpy()for k,v in r.items()})
            ar.put(f.with_suffix(".json"),dict(identity=[n,g,slot],sha=sha))
        print(n,g,i,round(time.time()-start,1),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    job,path,i,total=sys.argv[1:]
    run(Path(path),Path(job),int(i),int(total))
