"""Release one. The available information is a single 27-scalar packet."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure,clock
from .ledger62 import (PANELS,COUNTS,ar,thefile,STRATEGY,CHOICE,REGISTER,PRIOR,
                       weights,pilot,split,TICKS,commit,units,GAP)
from .ambiguity_policy import CANDIDATES,PRIMARY,RADIUS,robust,unpack
from .acquire62 import get
from .prospect import optimize
from .orders import initial,posterior
from .train_policy import policies
from .decision import decide
from .passage import states

STEP=512


def purchase(q,net,prior):
    choices=[]
    for name in CANDIDATES:
        if name==PRIMARY:
            m,b=unpack(net[name].path(q)[0])
            bound,_=robust(m,b,RADIUS)
            choice=bound.argmin(1)
        else:
            z,_=net[name].scores(q)
            assert torch.isfinite(z).all() and z.shape==(len(q),6)
            choice=z.argmax(1)
        choices.append(choice)
    choices.append(prior[q[:,27].long()])
    return torch.stack(choices,1),bound,m


@torch.no_grad()
def run(home,folder,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    reg=split(home)
    rows,_=weights(home,slot)
    legacy={t:policies(home/PRIOR,slot,t) for t in TICKS}
    fresh={t:get(home,slot,t)for t in TICKS}
    start=clock("cuda")
    banks=[states(GAP,i,"cuda")for i in range(6)]
    setup=clock("cuda")-start
    files={}
    latency=[]
    for p in PANELS:
        public,_=units(pilot(home,p,reg))
        x=torch.tensor(initial(public,GAP),device="cuda")
        old=posterior(public,GAP)
        start=clock("cuda")
        rule,stats,flat=optimize(x[:,:27],banks)
        analytic=clock("cuda")-start
        decisions=[]
        bounds=[]
        means=[]
        for t in TICKS:
            models,base=fresh[t]
            net=models[PRIMARY]
            for j in range(4):net.scores(x[:128])
            start=clock("cuda")
            for batch in x.split(128):net.scores(batch)
            primary=clock("cuda")-start
            start=clock("cuda")
            z,b,m=[torch.cat(items,0) for items in zip(*(purchase(q,models,base)
                                                    for q in x.split(STEP)))]
            own=clock("cuda")-start
            start=clock("cuda")
            omit=torch.cat([decide(legacy[t][0],q,legacy[t][1])[0]for q in x.split(STEP)])
            earlier=clock("cuda")-start
            a=np.column_stack((z.cpu().numpy(),rule.cpu().numpy(),omit.cpu().numpy(),old))
            assert a.shape==(len(x),len(STRATEGY)) and a.min()>=0 and a.max()<6
            assert torch.equal(z[:,0],b.argmin(1))
            assert torch.allclose(m.sum(1),torch.ones_like(m[:,0]),atol=1.e-5,rtol=1.e-5)
            decisions.append(a.astype("u1"))
            bounds.append(b.cpu().numpy())
            means.append(m.cpu().numpy())
            latency.append(dict(slot=slot,panel=p,tick=t,n=len(x),
                 primary=primary,trained=own,legacy=earlier,joint_covariance=analytic))
        files[p]=ar.pack(thefile(folder/str(slot),p),picks=np.stack(decisions),bound=np.stack(bounds),
             mean=np.stack(means),advice=stats.cpu().numpy())
        print("complete",slot,p,len(x),flush=True)
    record=dict(split=REGISTER,slot=slot,files=files,models={t:{r["method"]:r["sha"]for r in rows
          if r["reader_tick"]==t}for t in TICKS})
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
