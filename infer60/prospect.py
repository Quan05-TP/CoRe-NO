"""Companion release 1. Commit to a decision with 27 scalars only."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure,clock
from .registry import ar,CTRL,ACQ,CHOICES,ORDERS,TICKS,SLOTS,READERS,checked,thefile,snapshot,allfits
from .holdout import EQUATIONS,GAP,N,ROWS,SPLIT
from .geometry import APPRAISAL,NEW
from .orders import initial,posterior
from .decision import decide
from .train_policy import policies
from .passage import states,plan,BATCH

ORIGINAL="bd2d1d1b90e8b5c5f0b1aecf7a612a08231f6f7acad12315d14a7c14cb13f349"
REGISTER="f74d42f7361991aa78abd58223305683230a1082261de45b162946bf57a127b9"
CHOICE="orders61a"
PREDS="forecast61a"
MODEL=NEW+READERS
STRATEGY=APPRAISAL+CHOICES
assert len(set(MODEL))==len(MODEL)==52 and len(set(STRATEGY))==len(STRATEGY)==41
RECORDS=("upper","genie","within","negative_ratio","prior")


def manifest(home):
    d=checked(home/SPLIT/"manifest.json",REGISTER)
    assert set(d["panels"])==set(EQUATIONS) and d["gap"]==GAP
    hits={(p,i,c)for p,i,c,h in d["collisions"]}
    assert hits=={("diff",i,c)for i in range(N)for c in ("initial","block")}
    assert len(d["collisions"])==len(hits)
    return d["panels"]


def public(home,reg,p):
    v=ar.load(thefile(home/"pilot61a",p),reg[p]["pilot"])
    assert set(v)=={"v"} and v["v"].shape==(ROWS,27)
    return v["v"]


def optimize(pilot,banks):
    assert pilot.ndim==2 and pilot.size(1)==27
    n=len(pilot)
    grid=[]
    for first,last in banks:
        q=torch.cat([plan(chunk,first,last)[0]for chunk in pilot.split(BATCH)])
        grid.append(q)
    stats=torch.stack(grid,2)
    assert stats.shape==(n,len(RECORDS),6) and torch.isfinite(stats).all()
    # Tiny numerical differences in the common prior must not drive ties.
    v=stats[:,4]
    torch.testing.assert_close(v,v[:,:1].expand_as(v),rtol=2.e-6,atol=1.e-12)
    choice=stats[:,:4].argmin(2)
    flat=pilot.amax(1)==pilot.amin(1)
    choice[flat]=0
    return choice,stats,flat


def same_weights(home,slot):
    r=snapshot(home,ORIGINAL)
    ledger=allfits(home,slot)
    for t in TICKS:
        src=[w['sha']for w in ledger if w['reader_tick']==t]
        assert r["schedule"][t+str(slot)]["weights"]==src
    assert {w['method']:w['sha']for w in ledger if w['stage']=='read'}==r["weights"][str(slot)]
    return ledger


@torch.no_grad()
def execute(home,dest,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    reg=manifest(home)
    same_weights(home,slot)
    begin=clock("cuda")
    tables=[states(GAP,j,"cuda")for j in range(6)]
    setup=clock("cuda")-begin
    outputs={}
    elapsed={}
    legacy={t:policies(home/ACQ,slot,t)for t in TICKS}
    for p in EQUATIONS:
        pilot=public(home,reg,p)
        old=posterior(pilot,GAP)
        value=torch.tensor(initial(pilot,GAP),device="cuda")
        start=clock("cuda")
        rule,stats,flat=optimize(value[:,:27],tables)
        elapsed[p]=clock("cuda")-start
        picks=[]
        for t in TICKS:
            networks,prior=legacy[t]
            actions,unused=decide(networks,value,prior)
            a=np.concatenate([rule.cpu().numpy(),actions.cpu().numpy(),old],1)
            assert a.shape==(ROWS,len(STRATEGY)) and a.min()>=0 and a.max()<6
            picks.append(a.astype("u1"))
        outputs[p]=ar.pack(thefile(dest/str(slot),p),picks=np.stack(picks),
                             statistics=stats.cpu().numpy(),flat=flat.cpu().numpy())
        print("complete",slot,p,round(elapsed[p],3),flush=True)
    file=dest/str(slot)/"order.json"
    record=dict(register=REGISTER,source=ORIGINAL,slot=slot,files=outputs)
    if not file.exists():ar.put(file,dict(record,elapsed=elapsed,setup=setup))
    check=ar.get(file)
    assert all(check[k]==v for k,v in record.items())
    print("end",slot,flush=True)


def lock(home):
    reg=manifest(home)
    output={}
    seen={}
    dest=home/CHOICE
    for i in SLOTS:
        same_weights(home,i)
        d=ar.get(dest/str(i)/"order.json")
        assert (d["register"],d["source"],d["slot"])==(REGISTER,ORIGINAL,i)
        for p in EQUATIONS:
            q=ar.load(thefile(dest/str(i),p),d["files"][p])
            if i==0:seen[p]=q['picks'][0,:,:4]
            for pair in q["picks"]:assert np.array_equal(pair[:,:4],seen[p])
            assert ar.stamp(thefile(home/"pilot61a",p))==reg[p]["pilot"]
        output[str(i)]=d
    f=dest/"lock.json"
    ar.put(f,dict(register=REGISTER,source=ORIGINAL,choices=STRATEGY,readers=MODEL,
               tickets=output,clocks=TICKS,columns=RECORDS))
    print("lock",ar.stamp(f),flush=True)


def locked(home,key):
    d=checked(home/CHOICE/"lock.json",key)
    assert (d["register"],d["source"],tuple(d["clocks"]))==(REGISTER,ORIGINAL,TICKS)
    assert (tuple(d["choices"]),tuple(d["readers"]))==(STRATEGY,MODEL)
    return d


if __name__=="__main__":
    job,slot,home=sys.argv[1:]
    if job=="lock":lock(Path(home))
    else:
        assert job==CHOICE
        execute(Path(home),Path(job),int(slot))
