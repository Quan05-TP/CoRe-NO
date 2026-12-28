"""Eight lanes for the post-lock exploratory duration test on old cohorts."""
import sys,time,random
from pathlib import Path
import torch
from .archive import stamp,get,put
from .budget import configure,fit,purge,digest,clock
from .schedule import snapshot
from .source import SEEDS,INDEX
from .span import (archive_rows,read_train,read_loss,action_costs,payoff,value_loss,
                   Readout,Selector,READERS,SELECTORS,LAYOUTS,reveal)
from .span_source import generate
from .small import old_state
from .evaluate import await_fit

CLOCKS=("time","fixed")


def fit_one(fn,kind,stage,source,key,seed):
    dest=stage/f"{kind}.json"
    models=dest.with_suffix(".pt")
    reader=fn==Readout
    if not dest.exists():
        purge()
        lr=.00093 if reader else .00054
        limit,steps=(85.,16384) if reader else (24.,8192)
        net,stats,states=fit(kind,source,seed,limit=limit,steps=steps,lr=lr,factory=fn,
                            loss_fn=read_loss if reader else value_loss)
        put(dest,dict(stats=stats,bank=key,sha=snapshot(models,states)))
        del net
    doc=get(dest)
    if doc["bank"]!=key or doc["sha"]!=stamp(models) or doc["stats"]["seed"]!=seed:
        raise ValueError(("resume requires unchanged source",dest))
    states=old_state(models,"cpu")
    print("complete",kind,key[:9],seed,flush=True)
    return doc["stats"]["draw"],states


def restore(factory,kind,state,device):
    m=factory(kind)
    m.load_state_dict(state)
    return m.to(device).eval()


@torch.no_grad()
def fixed(pool,counts):
    idx=pool[:,50].long()
    return {INDEX[layout,0]:int(counts[idx==INDEX[layout,0]].double().mean(0).argmin())
            for layout in LAYOUTS}


@torch.no_grad()
def selected(context,models,default):
    assert context.shape[1]==57
    rows={}
    for name,net in models.items():
        scores=net(context)
        if not torch.isfinite(scores).all():raise ValueError(name)
        rows[name]=scores.argmax(1)
    ids=torch.zeros_like(context[:,50],dtype=torch.long)
    for k,v in default.items():ids[context[:,50]==k]=v
    rows["Fixed"]=ids
    return rows


@torch.no_grad()
def assess(reader,panel,policies,default):
    ret=[]
    for name,pitch,l,pool in panel:
        # Take action before scoring any counterfactuals.
        choice=selected(pool[:,:57].clone(),policies,default)
        truth=pool[:,182:]
        vals=action_costs(reader,pool).double()
        if not torch.isfinite(vals).all():raise ArithmeticError("invalid evaluation")
        def rms(x):return torch.linalg.vector_norm(x.double(),dim=1)/4.
        def metrics(x):
            sp=rms(x-x.mean(1,True))
            full=rms(x)
            return torch.stack((.8*sp+.2*full,sp,full),1)
        table={str(j+2):vals[:,j]for j in range(5)}
        for k,order in choice.items():
            paid=reveal(pool,order)
            y=metrics(truth-reader(paid))
            row=vals[torch.arange(len(truth),device=pool.device),order]
            torch.testing.assert_close(y,row,rtol=3.e-5,atol=1.e-7)
            table[k]=row
        table.update(Uniform=vals.mean(1),Hindsight=vals.min(1).values,Zero=metrics(truth))
        summary={k:x.sum(0).tolist()for k,x in table.items()}
        hist={k:torch.bincount(o,minlength=5).tolist()for k,o in choice.items()}
        ret.append(dict(panel=name,pitch=pitch,gap=l.gap,spacing=l.spacing,n=len(pool),
                        risks=summary,histogram=hist))
    return ret


def run(dest,slot,prior,archive,device="cuda"):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    if prior is not None:await_fit(prior/f"lane{slot}.log",slot,timeout=32400)
    print("span",slot,flush=True)
    seed=SEEDS[slot]+100000
    folder=dest/str(slot)
    folder.mkdir(exist_ok=True,parents=True)
    start=clock(device)
    pool=torch.cat([generate(1,k,16,128,8,device)for k in range(8)])
    train=read_train(pool,191937)
    del pool
    token=digest(train)
    print("reconstruction",slot,len(train),token,round(clock(device)-start,2),flush=True)
    order=list(READERS)
    random.Random(197943+slot).shuffle(order)
    draws=set()
    for kind in order:
        h,state=fit_one(Readout,kind,folder,train,token,seed)
        draws.add(h)
        del state
    assert len(draws)==1
    del train
    pool=generate(2,slot,32,128,6,device)
    raw=digest(pool)
    draws=set()
    for tick in CLOCKS:
        f=folder/tick
        f.mkdir(exist_ok=True)
        ref=old_state(folder/"History.pt","cpu")[tick]
        reader=restore(Readout,"History",ref,device)
        start=clock(device)
        inputs,costs=payoff(reader,pool)
        default=fixed(pool,costs)
        key=digest(inputs)
        meta=f/"bank.json"
        record=dict(rows=len(pool),raw=raw,bank=key,default={str(k):v for k,v in default.items()},
                    reader=stamp(folder/"History.pt"))
        if not meta.exists():put(meta,dict(**record,seconds=clock(device)-start))
        else:assert all(get(meta)[k]==v for k,v in record.items())
        order=list(SELECTORS)
        random.Random(531099+slot).shuffle(order)
        for kind in order:
            h,state=fit_one(Selector,kind,f,inputs,key,seed+99000)
            draws.add(h)
            del state
        del inputs,costs,reader
    assert len(draws)==1
    del pool
    panel=list(archive_rows(archive,device))
    for tick in CLOCKS:
        f=folder/tick
        default={int(k):v for k,v in get(f/"bank.json")["default"].items()}
        models={k:restore(Selector,k,old_state(f/(k+".pt"),"cpu")[tick],device)
                for k in SELECTORS}
        for name in READERS:
            g=f/f"old_{name}.json"
            if g.exists():continue
            m=restore(Readout,name,old_state(folder/(name+".pt"),"cpu")[tick],device)
            result=assess(m,panel,models,default)
            put(g,dict(archive=stamp(archive),reader=stamp(folder/(name+".pt")),results=result))
            del m
        del models
    print("end",slot,flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
