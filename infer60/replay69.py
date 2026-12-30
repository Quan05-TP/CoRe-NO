"""Development-only replay of frozen H69 weights on The Well.

Each stage requires its published parent digest. H69 official masks,
estimators, comparisons and tests are never mutated by this driver.
"""
from pathlib import Path
import sys
import torch
import numpy as np
from reach53.budget import configure
from reach53.frontier_train import restore
from reach53.horizon_forecast import references
from . import well69 as db,book69 as b,response69 as read,orderbook69 as decide
from . import orders69 as past,forecast69 as history
from .book69 import ar,design,meta,data,inherited as old

ORD="buy69b"
FORE="predict69b"
CPU="reference69b"
AUDIT="errors69b"
ACTIONS=b.SELECT+tuple("Old"+k for k in old.LEARN+b.NAMES+("Source",))
REFERENCE=tuple("Old"+k for k in old.LINEAR)
LEARNED=b.NEW+tuple("Old"+k for k in old.TRAINED)
READERS=LEARNED+REFERENCE
FIXED=tuple(ACTIONS.index("Old"+k)for k in b.NAMES)
assert len(READERS)==len(set(READERS))==101
assert len(ACTIONS)==len(set(ACTIONS))==38
PLANS=tuple((p,g)for p in db.PANELS for g in b.GAPS)


def name(p,g):return p+str(g)


def inventory(home,key):
    h=b.checked(home/db.ROOT/"inventory.json",key)
    assert len(h["records"])==55 and tuple(h["end"])==db.END
    assert all(h["prices"][str(g)]==db.grid.prices("Cavity",g)for g in b.GAPS)
    return h


def source(home,slot):
    rows,_=old.receipts(home,slot)
    return dict(current=b.hashes(b.receipts(home,slot)),old=old.hashlist(rows))


def arrays(home,inv,p,g,device):
    pilot=db.get(home,inv,p,g,"pilot")
    h=db.get(home,inv,p,g,"history")
    x,y=data.gather(torch.tensor(h,device=device),g)
    return torch.tensor(pilot,device=device),x,y


def extra(home,inv,p,g,pilot):
    q=db.get(home,inv,p,g,"extra")
    v=np.concatenate((np.broadcast_to(pilot[:,:,None],(*q.shape[:3],27)),q),-1)
    assert v.shape[1:]==(9,6,75) and v.dtype==np.float32
    return v


def units(x):
    """Prefer a reversible power of two including for float32 subnormals.

    At an extreme exponent spread, dividing by a number >1 can erase
    low bits. Fall back to the unscaled raw packet only on those rows.
    A scale below 2**-126 is raised to that value to stay normal.
    """
    assert x.dtype==np.float32 and x.shape[-1] in (27,75) and np.isfinite(x).all()
    large=np.abs(x).max(-1,keepdims=True)
    scale=np.ldexp(np.ones(large.shape,"d"),np.clip(np.frexp(large)[1],-126,126))
    raw=(x/scale).astype("f")
    scale[(raw*scale!=x).any(-1,keepdims=True)]=1.
    result=(x/scale).astype("f")
    assert np.isfinite(result).all()and np.array_equal(result*scale,x)
    return result,scale


def packet(v,g,a):
    z,u=units(v.cpu().numpy())
    tag=6*b.ADDRESS.index(g)+a
    payload=np.concatenate((z,np.full_like(z[...,:1],tag),np.ones_like(z[...,:1])),-1)
    return torch.tensor(payload,device=v.device),torch.tensor(u,device=v.device,dtype=v.dtype)


def legacy(net,default,g,q):
    for model in net.values():
        if callable(getattr(model,"geometry",None)):model.geometry(g,None)
    z=units(q.flatten(0,1).cpu().numpy())[0]
    u=torch.tensor(past.initial(z,g),device=q.device)
    return past.choose(net,default,u)[0].astype(np.uint8)


def validate_choice(p,choice):
    assert choice.dtype==np.uint8 and choice.max()<6
    assert choice.shape==(54*db.COUNTS[db.PANELS.index(p)],len(ACTIONS))
    assert (choice[:,FIXED]==np.arange(6)).all()


@torch.no_grad()
def orders(home,slot,key,device):
    inv=inventory(home,key)
    hashes=source(home,slot)
    root=home/ORD/str(slot)
    files={}
    for tick in b.TICKS:
        nets={k:design.get(home,slot,tick,k,device)[0]for k in b.policy.STRATEGIES}
        prior=ar.get(design.folder(home,slot,tick)/"source.json")["prior"]
        models,default=old.learn68.restore_all(home,slot,tick,device)
        for p,g in PLANS:
            tag=tick+name(p,g)
            path=root/(tag+".npz")
            q,x,y=arrays(home,inv,p,g,device)
            a=decide.choices(nets,g,x,y,q,prior[str(g)])
            picks=np.column_stack((a["choice"],legacy(models,default,g,q)))
            validate_choice(p,picks)
            files[tag]=b.save(path,picks=picks,cost=a["value"])
            print("complete",slot,tag,flush=True)
    ar.put(root/"proof.json",dict(parent=key,slot=slot,weights=hashes,files=files))


def stage(home,key,what):
    spec=b.checked(home/what/"seal.json",key)
    assert spec["stage"]==what and tuple(spec["choices"])==ACTIONS and tuple(spec["readers"])==READERS
    return spec


def reference(home,slot,key):
    order=stage(home,key,ORD)
    inv=inventory(home,order["inventory"])
    # Pair a smaller acoustic run with a larger thermal one on each lane.
    jobs=[(p,g,k)for p,g in PLANS for k in range(6)]
    buckets=[[]for _ in b.SLOTS]
    for j,job in enumerate(jobs):buckets[j%8].append(job)
    for p,g,a in buckets[slot]:
        pilot=db.get(home,inv,p,g,"pilot")
        q=extra(home,inv,p,g,pilot)[:,:,a].reshape(-1,75)
        v,scale=units(q)
        raw=references(v,db.grid.layout("Cavity",g)[a])
        assert tuple(raw)==old.ORIGINAL_LINEAR
        z=np.stack(list(raw.values()),1).astype("f")*scale[:,None]
        path=home/CPU/(name(p,g)+"_"+str(a)+".npz")
        sha=b.save(path,field=z)
        ar.put(path.with_suffix(".json"),dict(parent=key,p=p,g=g,a=a,sha=sha))
        print("complete",p,g,a,flush=True)


def old_model(home,slot,k,tick,device):
    f=old.match68.stage(home,k)/"fit"/(k+"_"+str(slot)+".json")
    doc=old.match68.verify(home,slot,k)
    assert ar.stamp(f.with_suffix(".pt"))==doc["file"]
    return restore(old.match68.factory(k),f,tick,device)


@torch.no_grad()
def predict(home,slot,key,device):
    order=stage(home,key,ORD)
    inv=inventory(home,order["inventory"])
    hashes=source(home,slot)
    assert hashes==order["slots"][str(slot)]["weights"]
    root=home/FORE/str(slot)
    files={}
    for tick in b.TICKS:
        bases,heads=read.restore(home,slot,tick,hashes["current"],device)
        archive={k:old_model(home,slot,k,tick,device)for k in old.TRAINED}
        for p,g in PLANS:
            tag=tick+name(p,g)
            path=root/(tag+".npz")
            if not path.exists():
                pilot,x,y=arrays(home,inv,p,g,device)
                q=extra(home,inv,p,g,pilot.cpu().numpy())
                v=torch.tensor(q,device=device)
                val,_=read.predict(g,x,y,v,bases,heads,measure=False,packer=packet)
                z,u=zip(*(packet(v[:,:,a].contiguous(),g,a)for a in range(6)))
                packets=torch.stack(z,2).flatten(0,1)
                scale=torch.stack(u,2).flatten(0,1).double()
                oldfields=[]
                for net in archive.values():
                    if callable(getattr(net,"geometry",None)):net.geometry(g,None)
                    oldfields.append((history.runnet(net,packets)*scale).cpu().numpy())
                fields=np.concatenate((val["field"],np.stack(oldfields,2)),2)
                assert fields.shape==(len(q)*9,6,len(LEARNED),16)
                b.save(path,field=fields,confidence=val["audit"][:,:,:4])
            stamp=ar.stamp(path)
            ar.put(path.with_suffix(".json"),dict(parent=key,sha=stamp))
            files[tag]=stamp
            print("complete",slot,tag,flush=True)
    ar.put(root/"proof.json",dict(parent=key,slot=slot,weights=hashes,files=files))


def seal(home,key,what):
    assert what in (ORD,FORE)
    pool={}
    controls={}
    inputs=key
    if what==FORE:
        order=stage(home,key,ORD)
        inputs=order["inventory"]
        for p,g in PLANS:
            for a in range(6):
                tag=name(p,g)+"_"+str(a)
                h=ar.get(home/CPU/(tag+".json"))
                assert h["parent"]==key and (h["p"],h["g"],h["a"])==(p,g,a)
                assert ar.stamp(home/CPU/(tag+".npz"))==h["sha"]
                controls[tag]=h["sha"]
    inventory(home,inputs)
    for s in b.SLOTS:
        root=home/what/str(s)
        d=ar.get(root/"proof.json")
        assert (d["slot"],d["parent"],d["weights"])==(s,key,source(home,s))
        assert len(d["files"])==8
        for t in b.TICKS:
            for p,g in PLANS:
                tag=t+name(p,g)
                f=root/(tag+".npz")
                sha=d["files"][tag]
                assert ar.stamp(f)==sha
                if what==ORD:validate_choice(p,ar.load(f,sha)["picks"])
                else:assert ar.get(f.with_suffix(".json"))==dict(parent=key,sha=sha)
        pool[s]=d
    path=home/what/"seal.json"
    ar.put(path,dict(stage=what,parent=key,inventory=inputs,choices=ACTIONS,readers=READERS,
                    slots=pool,controls=controls))
    print("H69B",what,ar.stamp(path),flush=True)


if __name__=="__main__":
    job,slot,home,key=sys.argv[1:]
    home=Path(home)
    configure()
    if job=="seal":seal(home,key,slot)
    else:
        assert int(slot)in b.SLOTS
        if job==CPU:reference(home,int(slot),key)
        else:
            dev="cuda"if torch.cuda.is_available()else"cpu"
            if dev=="cuda":assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
            {ORD:orders,FORE:predict}[job](home,int(slot),key,dev)
        print("end",slot,flush=True)
