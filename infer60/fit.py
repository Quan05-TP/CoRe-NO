"""Common paired clocks for the expanded training banks. One process per GPU."""
import sys, time, random
from pathlib import Path
import torch
from reach53 import archive as ar, gradient, origin, census_spatial, horizon_readers, path_operator
from reach53.disjoint_fit import loss
from reach53.schedule import snapshot, validate_record
from reach53.frontier_train import restore
from reach53.budget import configure, fit, purge
from .sources import create, verify, prepare

CONTROL = ("Gradient","NoReject","RawPlane","MeanShell","NoAtom","OneSweep","SelfScale",
           "OddGraph","KernelGraph","MaskedFNO","FilledFNO","DeepONet","Position","Senseiver","SHRED","SignedMLP")
SECONDS=165.
STEPS=32768
LR=.00054
SEEDS=(6011011,6011023,6011039,6011047,6011051,6011069,6011081,6011093)
TICKS=("time","fixed")


def model(name):
    if name in gradient.ARMS:return gradient.Gradient(name)
    if name in origin.ARMS:return origin.Origin(name)
    if name in horizon_readers.ALL:return horizon_readers.build(name)
    if name in census_spatial.NAMES:return census_spatial.Spatial(name)
    if name in path_operator.ARMS:return path_operator.Field(name)
    from .solver import make
    return make(name)


def objective(net,row,weight=.36):
    if isinstance(net,origin.Origin):return origin.objective(net,row,weight)
    if isinstance(net,path_operator.Field):return path_operator.objective(net,row,weight)
    if hasattr(net,"paired_loss"):return net.paired_loss(row)
    return loss(net,row,weight)


def check(root,slot,name):
    p=root/"fit"/f"{name}_{slot}.json"
    info=ar.get(p)
    validate_record(info,name,SEEDS[slot],LR,SECONDS,STEPS)
    assert info["file"]==ar.stamp(p.with_suffix(".pt"))
    return info,p


def load(root,slot,name,tick):
    meta,p=check(root,slot,name)
    return restore(model(name),p,tick),meta


def sequence(names,slot):
    seq=list(names)
    random.Random(601523).shuffle(seq)
    offset=len(seq)*slot//8
    return seq[offset:]+seq[:offset]


def wait_bank(home):
    start=time.monotonic()
    for i in range(8):
        for role in ("fit","choice","cal","dev"):
            while not (home/"source60a"/f"{role}{i}.json").exists():
                if time.monotonic()-start>600:raise TimeoutError((role,i))
                time.sleep(1.)


def run(home,dest,slot,names,boot=False):
    configure()
    assert slot in range(8) and torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.72)
    if boot:create(home,slot)
    wait_bank(home)
    folder=dest/"fit"
    folder.mkdir(exist_ok=True,parents=True)
    seed=SEEDS[slot]
    data,key,acts=prepare(home,seed)
    assert torch.isfinite(data).all() and data.shape[1]==93 and data.dtype==torch.float32
    print("ready",slot,len(data),key,acts,flush=True)
    opts=dict(factory=model,loss_fn=objective,lr=LR,batch=128)
    fit(names[0],data,619707,limit=12.,steps=128,**opts)
    reference=None
    for name in sequence(names,slot):
        p=folder/f"{name}_{slot}.json"
        purge()
        if not p.exists():
            print("start",slot,name,time.time(),flush=True)
            net,stats,weights=fit(name,data,seed,limit=SECONDS,steps=STEPS,**opts)
            ar.put(p,dict(source=key,actions=acts,stats=stats,file=snapshot(p.with_suffix(".pt"),weights)))
            del net,weights
        rec,_=check(dest,slot,name)
        assert (rec["source"],rec["actions"])==(key,acts)
        if reference is None:reference=rec["stats"]["draw"]
        assert reference==rec["stats"]["draw"]
        print("complete",slot,name,rec["stats"]["used"],time.time(),flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":
    dst,slot,root,family=sys.argv[1:]
    if family=="control":
        run(Path(root),Path(dst),int(slot),CONTROL,True)
    else:
        from .solver import ARMS
        names=ARMS if family=="main" else family.split(",")
        run(Path(root),Path(dst),int(slot),names)
