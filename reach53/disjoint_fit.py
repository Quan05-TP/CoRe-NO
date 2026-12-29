"""Development experiment on already released cohorts. No new test is opened."""
from pathlib import Path
import sys
import torch
from . import archive as ar
from .aperture_fit import fixed_actions
from .aperture_source import choose
from .budget import configure, fit, purge, digest
from .disjoint_source import bank
from .evaluate import await_fit
from .frontier import Ray
from .frontier_fit import balanced
from .horizon_readers import build
from .schedule import snapshot,validate_record

LEAD=("SelfScale","Chord","PlainHead","FullSlope","Neighbor","SignedBranch","Resolvent","DeepONet")
SEEDS=(830003,830009,830023,830027,830033,830047,830057,830059)
LR=.00054
LIMIT=65.
STEPS=12288


def factory(name):
    return Ray(name)if name=="Resolvent" else build(name)


def loss(net,batch,weight=.36):
    # Prepack the one purchased observation. Restore the target reference
    # for comparison with the shared objective in the historical readers.
    from .frames import risk,objective_pair
    from .frontier import slopes,centered
    from .aperture_reader import scale
    if isinstance(net,Ray):
        dc,b,score,unit=net.path(batch[:,:77])
        a,z=objective_pair(batch[:,77:],dc+b,unit)
        u,w=centered(a),centered(z)
        target=slopes(batch[:,77:],b.detach()*unit,net.radii)
        ce=torch.nn.functional.binary_cross_entropy_with_logits(2.*score,.5+.5*target,reduction="none")
        agree=(u*w).mean(-1)/(scale(u,.036)*scale(w,.036)).squeeze(1)
        return (.8*(risk(u,w)-.028*agree)+.2*risk(a,z)+.14*ce.mean(-1)).mean()
    f,v=net.estimate(batch[:,:77])
    y,q=objective_pair(batch[:,77:],f,v)
    return (.8*risk(centered(y),centered(q))+.2*risk(y,q)).mean()


def prepare(data,seed):
    b=fixed_actions(data,seed)
    return torch.cat((choose(data,b[:,-1].long()),data[:,-16:]),1)


def run(folder,slot,src):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    for i in range(8):await_fit(src/f"lane{i}.log",i,timeout=7200)
    seed=SEEDS[slot]
    torch.cuda.set_per_process_memory_fraction(.52)
    data=prepare(bank(src,0),seed)
    key=digest(data)
    fit(LEAD[0],data,62139,limit=3.,steps=128,factory=factory,loss_fn=loss)
    jobs=balanced(LEAD,slot)
    draw=None
    for name in jobs:
        f=folder/f"{name}_{slot}.json"
        purge()
        if not f.exists():
            net,stats,states=fit(name,data,seed,lr=LR,limit=LIMIT,steps=STEPS,factory=factory,loss_fn=loss)
            ar.put(f,dict(slot=slot,source=key,stats=stats,file=snapshot(f.with_suffix(".pt"),states)))
            del net,states
        m=ar.get(f)
        validate_record(m,name,seed,LR,LIMIT,STEPS)
        assert m["slot"]==slot and m["source"]==key and m["file"]==ar.stamp(f.with_suffix(".pt"))
        if draw is None:draw=m["stats"]["draw"]
        assert m["stats"]["draw"]==draw
        print("verified",name,slot,m["stats"]["used"],flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":
    folder,slot,src=sys.argv[1:]
    run(Path(folder),int(slot),Path(src))
