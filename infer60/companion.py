"""Companion release 2. Apply every reader separately to one paid packet."""
import sys,time
import numpy as np
import torch
from pathlib import Path
from reach53.budget import clock,configure,purge
from reach53.horizon_forecast import references
from reach53.aperture import design,make_packet
from .registry import (ar,table,SLOTS,TICKS,LINEAR,NEURAL,CTRL,SOLVER,ARMS,
                       thefile,snapshot,save,checked)
from .fit import load
from .prospect import (manifest,public,locked,REGISTER,ORIGINAL,PREDS,MODEL,NEW,
                       EQUATIONS,ROWS,GAP,same_weights)
from .passage import BATCH,states
from .geometry import correct,FIELDS

META="diagnostics"


def packet(home,p,reg):
    x=public(home,reg,p)
    r=ar.load(thefile(home/"extra61a",p),reg[p]["extra"])
    assert set(r)=={"v"} and r["v"].shape==(ROWS,6,48)
    return np.stack([make_packet(np.column_stack((x,r["v"][:,i])),i,GAP,np.ones(ROWS))
                     for i in range(6)],1)


def results(home,i,t):
    return home/PREDS/t/str(i)


@torch.no_grad()
def apply(home,slot,k):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    locked(home,k)
    reg=manifest(home)
    weights=snapshot(home,ORIGINAL)["weights"][str(slot)]
    same_weights(home,slot)
    orig=home/PREDS
    x={p:packet(home,p,reg)for p in EQUATIONS}
    setup=clock("cuda")
    banks=[states(GAP,i,"cuda")for i in range(6)]
    make=clock("cuda")-setup
    batch={p:torch.tensor(v,device="cuda")for p,v in x.items()}
    for t in TICKS:
        dest=results(home,slot,t)
        for name in NEURAL:
            extra=name=="Gradient"
            meta=dest/name/"proof.json"
            if not meta.exists():
                purge()
                net,doc=load(home/(SOLVER if name in ARMS else CTRL),slot,name,t)
                assert doc["file"]==weights[name]
                files={}
                elapsed={}
                latency={}
                for _ in range(4):net(batch[EQUATIONS[0]][:BATCH,0].contiguous())
                for p in EQUATIONS:
                    v=batch[p]
                    start=clock("cuda")
                    z=torch.stack([torch.cat([net(y)for y in v[:,a].contiguous().split(BATCH)])
                                   for a in range(6)],1)
                    elapsed[p]=clock("cuda")-start
                    assert z.shape==(ROWS,6,16)
                    out={"pred":z.cpu().numpy()}
                    if extra:
                        start=clock("cuda")
                        views=[]
                        for a in range(6):
                            seq=v[:,a].contiguous().split(BATCH)
                            ref=z[:,a].contiguous().split(BATCH)
                            views.append(tuple(torch.cat(items)for items in zip(
                                *(correct(b[:,:75],f,*banks[a])for b,f in zip(seq,ref)))))
                        pred,stats=[torch.stack(parts,1)for parts in zip(*views)]
                        latency[p]=clock("cuda")-start
                        out.update({m:pred[:,:,j].cpu().numpy()for j,m in enumerate(NEW)})
                        out[META]=stats.cpu().numpy()
                    files[p]=save(thefile(dest/name,p),**out)
                ar.put(meta,dict(slot=slot,tick=t,name=name,files=files,lock=k,
                          weights=doc["file"],seconds=elapsed,overhead=latency,setup=make if extra else 0.))
                del net
            d=ar.get(meta)
            assert (d["slot"],d["tick"],d["name"],d["lock"])==(slot,t,name,k)
            print("complete",slot,t,name,round(sum(d["seconds"].values())+
                 sum(d["overhead"].values()),3),flush=True)
    print("end",slot,flush=True)


def analytic(home,slot,key):
    configure()
    locked(home,key)
    reg=manifest(home)
    plans=design(GAP)
    # Partition by action, independent of any target values.
    dest=home/PREDS/"analytic"
    for task in range(slot,len(EQUATIONS)*6,8):
        p=EQUATIONS[task//6]
        a=task%6
        meta=dest/p/f"{a}.json"
        if not meta.exists():
            x=packet(home,p,reg)[:,a,:75]
            start=time.monotonic()
            d=references(x,plans[a])
            h=save(meta.with_suffix(".npz"),**{n:x.astype('f')for n,x in d.items()})
            ar.put(meta,dict(panel=p,a=a,hash=h,lock=key,elapsed=time.monotonic()-start))
        assert ar.get(meta)["lock"]==key
        print("complete",p,a,flush=True)
    print("end",slot,flush=True)

def seal(home,key):
    locked(home,key)
    reg=manifest(home)
    snap=snapshot(home,ORIGINAL)
    base=home/PREDS
    inventory={}
    elapsed=[]
    for p in EQUATIONS:
        for z in ("pilot","extra"):
            assert ar.stamp(thefile(home/(z+"61a"),p))==reg[p][z]
        for a in range(6):
            meta=base/"analytic"/p/f"{a}.json"
            e=ar.get(meta)
            assert (e["a"],e["panel"],e["lock"])==(a,p,key)
            ref=ar.load(meta.with_suffix(".npz"),e["hash"])
            assert set(ref)==set(LINEAR) and all(v.shape==(ROWS,16)for v in ref.values())
            inventory[f"ref/{p}/{a}"]=e["hash"]
    for slot in SLOTS:
        for t in TICKS:
            for name in NEURAL:
                dest=results(home,slot,t)/name
                proof=ar.get(dest/"proof.json")
                assert (proof["slot"],proof["name"],proof["tick"],proof["lock"])==(slot,name,t,key)
                assert proof["weights"]==snap["weights"][str(slot)][name]
                assert set(proof["files"])==set(EQUATIONS)
                for p in EQUATIONS:
                    h=ar.stamp(thefile(dest,p))
                    assert h==proof["files"][p]
                    inventory[f"{slot}/{t}/{name}/{p}"]=h
                elapsed.append(dict(slot=slot,clock=t,method=name,setup=proof["setup"],
                    seconds=sum(proof["seconds"].values()),all_corrections=sum(proof["overhead"].values()),
                    packets=6*len(EQUATIONS)*ROWS))
    table(base/"time.csv",elapsed)
    num=len(EQUATIONS)*(6*len(LINEAR)+len(SLOTS)*len(TICKS)*(len(NEURAL)+len(NEW)))
    f=base/"sealed.json"
    ar.put(f,dict(register=REGISTER,lock=key,clock=ar.stamp(base/"time.csv"),inventory=inventory,
                  auxiliary=FIELDS,tensors=num))
    print("sealed",ar.stamp(f),len(inventory),"arrays",num,flush=True)


def sealed(home,key):
    d=checked(home/PREDS/"sealed.json",key)
    assert d["register"]==REGISTER and tuple(d["auxiliary"])==FIELDS
    return d,locked(home,d["lock"])


def predictions(home,slot,t,p,d):
    store={}
    for a in range(6):
        item=ar.load(home/PREDS/"analytic"/p/f"{a}.npz",d["inventory"][f"ref/{p}/{a}"])
        for method,b in item.items():store.setdefault(method,[]).append(b)
    out={k:np.stack(v,1)for k,v in store.items()}
    for name in NEURAL:
        h=d["inventory"][f"{slot}/{t}/{name}/{p}"]
        u=ar.load(thefile(results(home,slot,t)/name,p),h)
        out[name]=u.pop("pred")
        if name=="Gradient":
            tags=u.pop(META)
            assert set(u)==set(NEW)
            out.update(u)
        else:assert not u
    assert set(out)==set(MODEL) and all(a.shape==(ROWS,6,16) for a in out.values())
    return out,tags


if __name__=="__main__":
    job,slot,home,key=sys.argv[1:]
    if job=="seal":seal(Path(home),key)
    elif job=="ref61a":analytic(Path(home),int(slot),key)
    else:
        assert job==PREDS
        apply(Path(home),int(slot),key)
