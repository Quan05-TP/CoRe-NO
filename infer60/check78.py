"""Preflight using a training archive. Never opens an H78 test record."""
from pathlib import Path
import sys,numpy as np,torch
from reach53.budget import configure
from . import compare78 as c,source74 as sim,score78 as score,transfer78 as tr
from .registry import ar,table,SLOTS
from .report69 import archive


@torch.no_grad()
def run(home,slot,root):
    configure()
    t=("fixed","time")[slot%2]
    buy,read=[c.build(home,slot,t,k)for k in ("buy","read")]
    results=[]
    for g in (14,4):
        h,q,y=sim.fetch(home,slot,"field",g,slot%3)
        h,q,y=[u[:4].cpu().numpy()for u in (h,q,y)]
        free=q[:,None,0,:27].copy()
        act=tr.acquire(g,h,free,buy)
        c.validate(act,"buy")
        fields=[]
        signals=[]
        for j in range(3):
            v=q[:,None,j].copy()
            ref=c.baseline(v,g,j)
            z,s=tr.predict(g,h,v,read,j,ref)
            fields.append(z)
            signals.append(s)
            # Vary the contents and order of all other batch members.
            h2=h.copy()
            h2[1:]*=-.6
            x=v.copy()
            x[1:]*=.13
            a2=tr.acquire(g,h2,x[...,:27],buy)
            np.testing.assert_array_equal(act["action"][0],a2["action"][0])
            z2,s2=tr.predict(g,h2,x,read,j,c.baseline(x,g,j))
            np.testing.assert_allclose(z[0],z2[0],atol=1.e-8,rtol=2.e-6)
            np.testing.assert_allclose(s[0],s2[0],atol=1.e-8,rtol=2.e-6)
        pred=dict(field=np.stack(fields,2),signal=np.stack(signals,2))
        c.validate(pred,"read")
        tensors=(pred["field"],y[:,None].astype("d"),act["action"].astype("int64"))
        vals,er=score.reduce(*[torch.as_tensor(v,device="cuda")for v in tensors])
        diff=score.verify({k:v.cpu().numpy()for k,v in vals.items()},score.cpu(*tensors))
        assert diff<2.e-9
        results.append(dict(slot=slot,clock=t,gap=g,readers=len(c.READERS),policies=len(c.ACTIONS),
                     layout=3,n=4,unrelated_batch_changed=1,err=diff))
        print("complete",slot,g,diff,flush=True)
    ar.put(root/f"test{slot}.json",results)
    print("end",slot,flush=True)


def collect(home,root):
    tests=[r for i in SLOTS for r in ar.get(root/f"test{i}.json")]
    assert len(tests)==16
    table(root/"test.csv",tests)
    archive(home,root,["test.csv"],"check78_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(stage))
    else:run(Path(path),int(slot),Path(stage))
