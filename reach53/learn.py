"""Development of conditional moments, adaptive designs and posterior updates."""
from pathlib import Path
import torch
import time
import sys
import random
import io
from .innovation import Innovation, labels
from .utility import draws, shared, paired, cost
from .design_study import old_data
from .decision import common_features, Design
from .pilot import build
from .budget import configure, fit, report, digest, purge, write_once
from .small import old_state
from .geometry import ACTIVE, PAIRS
from .source import SEEDS


VARIANTS=("Innovation","Factor","UpdateOnly","Diagonal","NoMoments","JointFree")


def as_batch(o,y,t,l):
    common=shared(o,t,l)
    z,target=labels(o,y,common)
    return torch.cat([common,z,target],1)


def source(stage,slot,device="cuda",n=256,batches=768):
    dataset=torch.cat([as_batch(o,y,t,l)for l,(o,y,t)in draws(stage,slot,batches,n,device)])
    assert dataset.shape==(batches*n,117) and torch.isfinite(dataset).all()
    return dataset


def loss(net,batch,weight):
    return net.loss(batch[:,:71],batch[:,71:101],batch[:,101:])


@torch.no_grad()
def predictions(net,batch,cap=512):
    rows=[]
    for b in batch.split(cap):
        packet,z,y=b[:,:71],b[:,71:101],b[:,101:]
        _,_,rate,unit=common_features(packet)
        sc=unit*rate
        pred,mu,_,_,_,_,_,_=net.evaluate_all(packet,z)
        base=mu[:,30:]@net.unit.T
        score,var,prior,drop=net.choose(packet)
        before=cost(base,y)*sc[:,0]
        after=cost(pred,y[:,None])*sc
        relative=cost(y,0.)*sc[:,0]
        size=prior[:,1:].sum(-1).clamp_min(1.e-5)
        # Predicted risk for the chosen action on the original spatial scale.
        choice=score.argmax(-1)
        chosen_drop=drop[torch.arange(len(drop),device=drop.device),choice,1:].sum(-1)
        risk=(size-chosen_drop).clamp_min(0.).sqrt()*sc[:,0]/4.
        rows.append((score,var,before,after,relative,risk))
    return [torch.cat(x)for x in zip(*rows)]


@torch.no_grad()
def fixed_actions(net,batch):
    vals=predictions(net,batch)[3]
    return torch.stack([vals[batch[:,69]==i].mean(0).argmin()for i in range(6)])


@torch.no_grad()
def test(net,batch,fixed,external=None,cross=None):
    value,var,before,actual,denom,risk=predictions(net,batch)
    idx={"Adaptive":value.argmax(1),"Variance":var.argmax(1),
         "Original":torch.zeros_like(fixed[:1]).expand(len(value)),
         "Fixed":fixed.index_select(0,batch[:,69].long())}
    if external:idx.update(external)
    def assess(L):
        row={k:L.gather(1,j[:,None]).flatten() for k,j in idx.items()}
        row.update(Uniform=L.mean(1),Hindsight=L.min(1).values)
        return {k:float(v.double().sum())for k,v in row.items()}
    sums=assess(actual)
    chosen=actual.gather(1,idx["Adaptive"][:,None]).flatten()
    sums.update(Before=float(before.double().sum()),Denom=float(denom.double().sum()))
    result={"self":sums}
    if cross is not None:result["cross"]=assess(cross)
    # Diagnostic only. The exact risk orders use no target-side training.
    z=torch.stack([risk,chosen,denom],1).double()
    z=z[z[:,0].argsort()]
    bins=torch.stack([x.sum(0)for x in z.chunk(5)])
    result["risk"]=bins.tolist()
    result["hist"]=torch.bincount(idx["Adaptive"],minlength=45).tolist()
    return result


@torch.no_grad()
def benchmarks(reader,design,panel):
    grouped={}
    for key,l,o,y,t in panel:
        batch=as_batch(o,y,t,l)
        g,f,s,v=design(batch[:,:71])
        L=paired(reader,o,y,t,l)
        grouped.setdefault(key,[]).append((batch,s.argmax(-1),v.argmax(-1),L))
    for key,vals in grouped.items():
        batch,s,v,L=(torch.cat(x)for x in zip(*vals))
        yield key,(batch,dict(Law=s,LawVariance=v),L)


def trial(dest,slot,old,prev,readers):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    for _ in range(3000):
        text=(prev/f"lane{slot}.log").read_text()
        if "end "+str(slot) in text or "Traceback (" in text:break
        time.sleep(2.)
    else:raise TimeoutError(slot)
    seed=SEEDS[slot]-50000
    print("generate",slot,flush=True)
    train=source(7,slot)
    # A distinct simulator bank for choosing a single fixed action per layout.
    calibration=source(8,slot,n=128,batches=192)
    valid=source(9,slot,n=128,batches=192)
    stamp=digest(train)
    reader=build("SingleHead").cuda().eval()
    reader.load_state_dict(old_state(readers/"base"/f"SingleHead_{SEEDS[slot]-20000}.pt","cuda"))
    panel=dict(benchmarks(reader,Design().cuda(),old_data(old,"cuda")))
    agenda=list(VARIANTS)
    random.Random(7800+slot).shuffle(agenda)
    for variant in agenda:
        path=dest/f"{variant}{slot}.json"
        if path.exists():continue
        purge()
        print("begin",slot,variant,flush=True)
        net,stats,states=fit(variant,train,seed,limit=65.,steps=12288,
                             batch=128,factory=Innovation,loss_fn=loss)
        results={}
        for tag in ("fixed","time"):
            net.load_state_dict(states[tag])
            fixed=fixed_actions(net,calibration)
            r={"Sim":test(net,valid,fixed)}
            for key,(b,other,L) in panel.items():
                r[key]=test(net,b,fixed,other,L)
            results[tag]=dict(values=r,fixed=fixed.tolist())
        buf=io.BytesIO()
        torch.save(states,buf)
        write_once(path.with_suffix(".pt"),buf.getvalue())
        report(path,dict(stats=stats,results=results,bank=stamp))
        print("done",slot,variant,flush=True)
        del net,states
    print("end",slot,flush=True)


if __name__=="__main__":
    trial(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]))
