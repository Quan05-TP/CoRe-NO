"""Cross selectors with readers. All labels here are simulated or H52 development."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from .geometry import ACTIVE
from .source import SEEDS
from .utility import (Design, shared, paired, actions, draws, assemble, fit,
                      fixed_design, diagnose, cost, expand_packet)
from .pilot import build
from .small import old_state


def old_data(path,device):
    panel = dict(np.load(path,allow_pickle=False))
    points = {tuple(x):i for i,x in enumerate(panel.pop("sites"))}
    from .geometry import CORE
    def slices():
        for key,a in panel.items():
            # Two distinct target ticks and two sampling periods.
            base_dt = 84./55. if key.startswith("Buoyant") else 2./101.
            for layout in ACTIVE:
                e = [points[x] for x in layout.sites()]
                c = [points[x] for x in CORE]
                x = np.stack([a[:,:,t+np.array(layout.times())][...,e] for t in (4,6)],axis=2)
                y = np.stack([a[:,:,t,c]-a[:,:,t-1,c] for t in (4,6)],axis=2)
                x = torch.as_tensor(x,device=device).view(-1,3,33)
                y = torch.as_tensor(y,device=device).view(-1,1,16)
                dt = torch.full((len(x),1),base_dt,device=device)
                yield key[:-1],layout,x,y,dt
    return list(slices())


@torch.no_grad()
def evaluate(panel,readers,selectors,D):
    raw={}
    for key,l,o,y,t in panel:
        g,f,s,v=D(shared(o,t,l))
        code=torch.full((len(o),),ACTIVE.index(l),device=o.device,dtype=torch.long)
        cache={reader:paired(r,o,y,t,l) for reader,r in readers.items()}
        for name,(fixed,models)in selectors.items():
            idx=actions((g,f,s,v,None,code),fixed,models)
            for reader,r in readers.items():
                L=cache[reader]
                costs={k:L.gather(1,j[:,None]).flatten() for k,j in idx.items()}
                costs.update(UniformMean=L.mean(1),Hindsight=L.min(1).values)
                for k,a in costs.items():
                    u="/".join([key,reader,name,k])
                    if u not in raw:
                        raw[u]=torch.zeros(2,device=o.device,dtype=torch.float64)
                    raw[u][0]+=a.double().sum()
                    raw[u][1]+=cost(y[:,0],0.).double().sum()
    return {k:w.tolist() for k,w in raw.items()}


def trial(dest,slot,old,prev,source):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    seed=SEEDS[slot]-20000
    D=Design().to("cuda")
    panel=old_data(old,"cuda")
    for _ in range(1000):
        log=(prev/f"lane{slot}.log").read_text()
        if "end "+str(slot) in log or "Traceback (" in log:break
        time.sleep(3.)
    else:raise TimeoutError(slot)
    readers,selectors={},{}
    for k in ("SingleHead","Bridge","Path"):
        reader=build(k).cuda().eval()
        path=(prev if k=="Path" else source/"base")/f"{k}_{seed}.pt"
        reader.load_state_dict(old_state(path,"cuda"))
        readers[k]=reader
        start=time.monotonic()
        print("labels",slot,k,flush=True)
        bank=assemble(reader,D,draws(5,slot,384,192,"cuda"),"cuda")
        at=time.monotonic()
        policies={s:fit(s,bank,4096,seed+97000)for s in ("Conditional","DirectValue","NoResidual")}
        fixed=fixed_design(bank)
        valid=assemble(reader,D,draws(6,slot,96,96,"cuda"),"cuda")
        report=diagnose(valid,fixed,policies)
        state=dict(fixed=fixed.cpu(),**{s:v.state_dict()for s,v in policies.items()})
        torch.save(state,dest/f"policy{k}_{slot}.pt")
        res=dict(fixed=fixed.tolist(),scores=report,labels=at-start,total=time.monotonic()-start)
        (dest/f"value{k}_{slot}.json").write_text(json.dumps(res,allow_nan=False))
        print("done",slot,k,report,flush=True)
        selectors[k]=fixed,policies
        del bank,valid
    report=evaluate(panel,readers,selectors,D)
    (dest/f"assess{slot}.json").write_text(json.dumps(report,allow_nan=False))
    print("end",slot,flush=True)


if __name__=="__main__":
    trial(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]))
