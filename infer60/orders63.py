"""One packet per query. No model may see any optional scalar before commit."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure,clock
from .ledger63 import (PANELS,ar,thefile,STRATEGY,CHOICE,REGISTER,PRIOR,weights,pilot,split,
                       TICKS,commit,units,GAP,BASE_LOCK,previous)
from .subspace63 import Continue
from .acquire62 import get
from .orders62 import purchase,STEP
from .prospect import optimize
from .orders import initial,posterior
from .train_policy import policies
from .decision import decide
from .passage import states


@torch.no_grad()
def run(home,folder,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    previous(home,BASE_LOCK)
    reg=split(home)
    rows,_=weights(home,slot)
    legacy={t:policies(home/PRIOR,slot,t) for t in TICKS}
    fresh={t:get(home,slot,t) for t in TICKS}
    banks=[states(GAP,i,"cuda") for i in range(6)]
    start=clock("cuda")
    law=Continue(GAP,"cuda",multiple=False)
    setup=clock("cuda")-start
    files={}
    latency=[]
    for p in PANELS:
        public,_=units(pilot(home,p,reg))
        x=torch.tensor(initial(public,GAP),device="cuda")
        old=posterior(public,GAP)
        rule,_,_=optimize(x[:,:27],banks)
        for _ in range(3):law.decide(x[:128,:27])
        start=clock("cuda")
        choice,criteria=[torch.cat(w) for w in zip(*(law.decide(q[:,:27]) for q in x.split(128)))]
        elapsed=clock("cuda")-start
        decisions=[]
        for t in TICKS:
            models,base=fresh[t]
            z=torch.cat([purchase(q,models,base)[0] for q in x.split(STEP)])
            omit=torch.cat([decide(legacy[t][0],q,legacy[t][1])[0] for q in x.split(STEP)])
            a=np.column_stack((torch.cat((choice,z,rule,omit),1).cpu().numpy(),old))
            assert a.shape==(len(x),len(STRATEGY)) and a.min()>=0 and a.max()<6
            decisions.append(a.astype("u1"))
        latency.append(dict(slot=slot,panel=p,n=len(x),seconds=elapsed))
        files[p]=ar.pack(thefile(folder/str(slot),p),picks=np.stack(decisions),
                         criteria=criteria.cpu().numpy())
        print("complete",slot,p,len(x),flush=True)
    record=dict(split=REGISTER,slot=slot,files=files,models={t:{r["method"]:r["sha"] for r in rows
          if r["reader_tick"]==t} for t in TICKS})
    path=folder/str(slot)/"order.json"
    if not path.exists():ar.put(path,dict(record,setup=setup,timing=latency))
    d=ar.get(path)
    assert all(d[k]==v for k,v in record.items())
    print("end",slot,flush=True)


if __name__=="__main__":
    job,slot,home=sys.argv[1:]
    if job=="lock":commit(Path(home))
    else:
        assert job==CHOICE
        run(Path(home),Path(job),int(slot))
