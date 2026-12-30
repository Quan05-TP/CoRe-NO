"""Lock all 99 decision rules given pilot and measured exterior only."""
from pathlib import Path
import torch,sys,time
import numpy as np
from reach53.budget import configure,clock
from . import book70 as b,support70 as sup,orders69
from .book70 import ar,past,policy as rule,ask as train,REGISTER,PURCHASE,SELECT


def convert(v):return v.flatten(0,1).contiguous()


@torch.no_grad()
def decide(pack,g,x,y,pilot):
    q=pack["nets"]
    z=convert(rule.explain(g,x,y,pilot,pack["base"]))
    values=[q[k].scores(z)for k in rule.STRATEGIES]
    # Empirical improvements relative to the same average layout cost.
    actions=z[:,rule.COMMON:].reshape(len(z),6,-1)
    mean=actions[:,:,0]
    local=actions[:,:,rule.STATIC]
    worst=actions[:,:,rule.K]
    prior=torch.zeros_like(mean)
    prior[:,int(pack["pricing"][str(g)])]=1.
    broken=convert(rule.explain(g,x,y.roll(8,1),pilot,pack["base"]))
    reverse=pilot.unflatten(-1,(3,9)).flip(-2).flatten(-2)
    rev=convert(rule.explain(g,x,y,reverse,pack["base"]))
    key=q[train.POLICY]
    values+= [-mean,-local,-worst,prior,key.scores(broken),key.scores(rev)]
    pred=key(z)
    scores=torch.stack(values,1)
    assert scores.size(1)==len(SELECT)
    assert torch.isfinite(scores).all()and torch.isfinite(pred).all()
    return scores.argmax(-1).byte().cpu().numpy(),pred.cpu().numpy()


def check(d,p):
    a=d["choice"]
    assert set(d)=={"choice","estimate"} and a.dtype==np.uint8
    assert a.shape==(b.COUNTS[p],len(b.ACTIONS))and (a[:,b.FIXED]==np.arange(6)).all()
    assert a.max()<6 and d["estimate"].shape==(len(a),6,4)and np.isfinite(d["estimate"]).all()
    assert np.array_equal(a[:,0],d["estimate"][:,:,0].argmin(1))


@torch.no_grad()
def run(home,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    inv=b.identities(home)
    weights,rows=b.proof(home,slot)
    _,_,signed,carry=past.sealed(home,b.OLD)
    files={}
    clockbook=[]
    root=b.folder(home,PURCHASE,slot)
    states={g:orders69.constructs(g,"cuda")for g in b.GAPS}
    for tick in b.TICKS:
        pack=sup.initialize(home,slot,tick,"cuda")
        for p,g in b.PLANS:
            f=b.path(home,PURCHASE,slot,tick,p,g)
            tag=tick+b.name(p,g)
            entry=f.with_suffix(".json")
            if not entry.exists():
                pil,x,y=b.pilots(home,inv,p,g,"cuda")
                start=clock("cuda")
                choices,v=decide(pack,g,x,y,pil)
                end=clock("cuda")
                if p in b.FRESH:other=sup.past_choices(pack,g,x,y,pil,states[g])
                else:other=past.purchases(home,slot,tick,p,g,signed,carry)[0]
                duration=clock("cuda")-end
                d=dict(choice=np.column_stack((choices,other)),estimate=v)
                check(d,p)
                sha=b.save(f,**d)
                ar.put(entry,dict(sha=sha,parent=REGISTER,tag=tag,weights=weights,
                         timing=dict(slot=slot,tick=tick,panel=p,gap=g,n=len(v),
                         methods=end-start,old=duration,reused=p in past.PANELS)))
            spec=ar.get(entry)
            assert spec["weights"]==weights and spec["parent"]==REGISTER and spec["tag"]==tag
            assert ar.stamp(f)==spec["sha"]
            files[tag]=spec["sha"]
            clockbook.append(spec["timing"])
            print("complete",slot,tag,round(spec["timing"]["methods"],3),flush=True)
    ar.put(root/"proof.json",dict(inputs=b.inventory(),parent=REGISTER,weights=weights,
                                  files=files,timing=clockbook,slot=slot))
    print("end",slot,flush=True)


def seal(home):
    inv=b.identities(home)
    root=home/PURCHASE
    slots={}
    records=[]
    timings=[]
    for slot in b.SLOTS:
        proof=ar.get(b.folder(home,PURCHASE,slot)/"proof.json")
        r=b.receipts(home,slot)
        assert proof["inputs"]==b.inventory()and proof["parent"]==REGISTER and proof["slot"]==slot
        assert proof["weights"]["trained"]==b.hashes(r)
        assert proof["weights"]["source"]==b.replay.source(home,slot)
        assert len(proof["timing"])==len(proof["files"])==32
        records.extend(r)
        timings.extend(proof["timing"])
        slots[str(slot)]=proof
        for t in b.TICKS:
            for p,g in b.PLANS:
                d=b.load(home,dict(stage=PURCHASE,slots=slots),slot,t,p,g)
                check(d,p)
    assert len(records)==336 and len(timings)==256
    tables={}
    for name,rows in (("fits",records),("purchase",timings)):
        b.table(root/(name+".csv"),rows)
        tables[name]=ar.stamp(root/(name+".csv"))
    f=root/"seal.json"
    ar.put(f,dict(stage=PURCHASE,inputs=b.inventory(),parent=REGISTER,
           actions=b.ACTIONS,readers=b.READERS,slots=slots,tables=tables))
    b.registered(home,ar.stamp(f),PURCHASE)
    print("H70 PURCHASE",ar.stamp(f),"fits",tables["fits"],flush=True)


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    if job=="lock":seal(Path(home))
    else:
        assert job==PURCHASE
        run(Path(home),int(i))
