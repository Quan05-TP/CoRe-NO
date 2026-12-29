"""First phase of the common, simulation-only reader training."""
from pathlib import Path
import sys
import torch
from . import archive as ar
from .aperture_fit import fixed_actions,CLOCKS
from .aperture_source import choose
from .budget import configure,digest,fit,purge
from .disjoint_fit import loss
from .evaluate import await_fit
from .frontier_fit import balanced
from .horizon_readers import ALL,build
from .schedule import snapshot,validate_record
from .shell_fit import training

SEEDS=(961109,961121,961133,961147,961157,961169,961177,961199)
LIMIT=78.
STEPS=16384
LR=.00054
ROWS=1658880


def sample(root,seed):
    raw=training(root,0)
    assert len(raw)==ROWS
    key=digest(raw)
    order=fixed_actions(raw,seed)[:,-1]
    plan=digest(order)
    return torch.cat([choose(raw,order.long()),raw[:,-16:]],1),key,plan


def train(home,slot,root,methods=ALL,factory=build,objective=loss,prior="field55a"):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(root/prior/f"lane{slot}.log",slot,timeout=38000)
    torch.cuda.set_per_process_memory_fraction(.53)
    (home/"fit").mkdir(parents=True,exist_ok=True)
    seed=SEEDS[slot]
    data,key,plan=sample(root,seed)
    opts=dict(lr=LR,batch=128,factory=factory,loss_fn=objective)
    fit(methods[0],data,92759,limit=16.,steps=128,**opts)
    draw=None
    for name in balanced(methods,slot):
        f=home/"fit"/f"{name}_{slot}.json"
        p=f.with_suffix(".pt")
        purge()
        if not f.exists():
            model,stats,states=fit(name,data,seed,limit=LIMIT,steps=STEPS,**opts)
            ar.put(f,dict(source=key,actions=plan,stats=stats,file=snapshot(p,states)))
            del model,states
        m=ar.get(f)
        validate_record(m,name,seed,LR,LIMIT,STEPS)
        assert (key,plan,ar.stamp(p))==(m["source"],m["actions"],m["file"])
        if draw is None:draw=m["stats"]["draw"]
        assert m["stats"]["draw"]==draw
        print("checked",slot,name,m["stats"]["used"],flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":train(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
