"""Construct and seal purchases without accessing a single optional packet."""
from pathlib import Path
import torch,sys,time
import numpy as np
from reach53.budget import configure,clock
from . import book69 as b,orders69 as old,innovation69 as rule
from .book69 import ar,design,meta
from . import fit as bank


@torch.no_grad()
def choices(nets,g,x,y,pilot,prior):
    n,m=pilot.shape[:2]
    z=rule.explain(g,x,y,pilot).flatten(0,1)
    assert torch.isfinite(z).all()
    val={k:nets[k].scores(z) for k in rule.STRATEGIES}
    state=nets[design.POLICY](z)
    shared=rule.clean(z)
    # Two falsifications. Destroy the link of the local pilot to the old
    # response at the same time, or reverse the three current pilot times.
    shuffled=rule.explain(g,x,y.roll(8,1),pilot).flatten(0,1)
    rev=rule.explain(g,x,y,pilot.view(n,m,3,9).flip(2).flatten(2)).flatten(0,1)
    baseline=torch.zeros_like(shared[0])
    baseline[:,prior]=1.
    others=(*shared,baseline,nets[design.POLICY].scores(shuffled),nets[design.POLICY].scores(rev))
    assert len(b.CONTROL)==len(others)
    val.update(dict(zip(b.CONTROL,others)))
    assert tuple(val)==b.SELECT
    values=torch.stack(list(val.values()),1)
    assert torch.isfinite(values).all() and torch.isfinite(state).all()
    return dict(choice=values.argmax(2).to(torch.uint8).cpu().numpy(),
                value=values[:,0].cpu().numpy(),estimate=state.cpu().numpy(),
                raw=z[:,rule.COMMON:].view(-1,6,rule.STATIC+rule.LOCAL)[:,:,[0,1,2,3,4,13,14]].cpu().numpy())


def order(home,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    weights=b.hashes(b.receipts(home,slot))
    reg=b.split(home)
    folder=home/b.PURCHASE/str(slot)
    files={}
    timing=[]
    for tick in b.TICKS:
        start=clock("cuda")
        nets={k:design.get(home,slot,tick,k)[0]for k in rule.STRATEGIES}
        q=ar.get(design.folder(home,slot,tick)/"source.json")
        prep=clock("cuda")-start
        for p,g in b.plans():
            pilot,x,y=b.arrays(home,p,g,reg,"cuda")
            start=clock("cuda")
            out=choices(nets,g,x,y,pilot,q["prior"][str(g)])
            duration=clock("cuda")-start
            dest=b.orderfile(home,slot,tick,p,g)
            key=tick+b.tag(g,p)
            validate(p,out)
            files[key]=b.save(dest,**out)
            timing.append(dict(slot=slot,tick=tick,panel=p,gap=g,queries=b.COUNTS[p],
                               seconds=duration,load_seconds=prep))
            print("complete",slot,key,len(out["choice"]),flush=True)
    f=folder/"order.json"
    q=dict(weights=weights,files=files,slot=slot,inventory=b.REGISTER)
    if not f.exists():ar.put(f,dict(q,timing=timing))
    doc=ar.get(f)
    assert all(doc[k]==v for k,v in q.items())
    print("end",slot,flush=True)


def validate(p,z):
    n=b.COUNTS[p]
    assert set(z)=={"choice","value","raw","estimate"}
    assert z["choice"].shape==(n,len(b.SELECT))and z["choice"].dtype==np.uint8
    assert z["choice"].max()<6
    assert z["value"].shape==(n,6)and z["estimate"].shape==(n,6,3)and z["raw"].shape==(n,6,7)
    assert all(np.isfinite(q).all()for q in z.values())
    est=z["estimate"]
    calc=-est[:,:,0]-.13*np.logaddexp(0.,est[:,:,1])
    np.testing.assert_allclose(calc,z["value"],rtol=1.e-5,atol=2.e-6)
    assert (z["value"].argmax(1)==z["choice"][:,0]).all()


def register(home):
    old.commit(home)
    original=ar.stamp(home/b.ORD/"locked.json")
    legacy=b.inherited.locked(home,original)
    slots={}
    inputs=[]
    systems=[]
    timing=[]
    for slot in b.SLOTS:
        stamps=b.receipts(home,slot)
        systems.extend(stamps)
        doc=ar.get(home/b.PURCHASE/str(slot)/"order.json")
        assert doc["weights"]==b.hashes(stamps) and doc["inventory"]==b.REGISTER and doc["slot"]==slot
        slots[str(slot)]=doc
        assert len(doc["timing"])==len(doc["files"])==16
        timing.extend(doc["timing"])
        for t in b.TICKS:
            train=ar.get(meta.path(home,slot,t)/"data.json")
            purchase=ar.get(design.folder(home,slot,t)/"source.json")
            source=ar.get(home/b.bank.FOLDER/(str(slot)+"_source.json"))
            assert purchase["trial"]!=train["key"]!=source["key"]
            assert not {x[-1]for x in purchase["sources"]}.intersection(x[-1]for x in source["sources"])
            inputs.append(dict(slot=slot,tick=t,base_sha=source["key"],base_n=source["shape"][0],
                               adapt_sha=train["key"],adapt_n=train["shape"][0],choice_sha=purchase["trial"],
                               choice_n=purchase["shape"][0],load_s=source["load_seconds"],
                               features_s=train["load_seconds"],decisions_s=purchase["seconds"]))
            for p,g in b.plans():
                a,out=b.purchases(home,slot,t,p,g,{"slots":slots},legacy)
                validate(p,out)
                assert np.all(a[:,b.SELECT.index("PilotSource")]==purchase["prior"][str(g)])
    assert len(systems)==416 and len(inputs)==16 and len(timing)==128
    tables={}
    for name,rows in (("receipts",systems),("inputs",inputs),("order",timing)):
        f=home/b.PURCHASE/(name+".csv")
        b.table(f,rows)
        tables[f.name]=ar.stamp(f)
    dest=home/b.PURCHASE/"lock.json"
    ar.put(dest,dict(slots=slots,inputs=b.REGISTER,original=original,tables=tables,choices=b.ACTIONS,
                     readers=b.READERS))
    b.locked(home,ar.stamp(dest))
    print("H69 PURCHASE",ar.stamp(dest),"original",original,"tables",tables,flush=True)


if __name__=="__main__":
    task,i,home=sys.argv[1:]
    if task=="lock":register(Path(home))
    else:
        assert task==b.PURCHASE
        order(Path(home),int(i))
