"""Matched residual fitting with a shared episode builder and two budgets."""
from pathlib import Path
import math,sys,time,torch
from reach53.budget import configure,clock,snapshot,digest,purge,RATES
from reach53.schedule import snapshot as save_weights
from . import inputs83 as m,transfer83 as ch,train81 as core,train80 as tr
from .registry import ar,save
from . import source74 as old,sequence81 as sim
ARMS=ch.ARMS
SEED=832113442
LIMIT=210.
UPDATES=32768
CUTS=core.CUTS
STAGE="train83a"
CACHE="cross83a"


def chunks(home,i,role):
    for g in old.l.GAPS:
        for k in range(len(old.KINDS)):
            h,x,y=old.fetch(home,i,role,g,k)
            yield g,h,x[:,0],y
    for b in range(sim.BLOCKS[role]):
        yield from sim.data(home/sim.SRC,i,role,b)


@torch.no_grad()
def build(home,i,role,batch=64):
    root=home/CACHE/str(i)
    root.mkdir(parents=True,exist_ok=True)
    seen=[]
    begin=clock("cuda")
    for k,(g,h,q,y)in enumerate(chunks(home,i,role)):
        f=root/f"{role}_{k}.npz"
        stamp=f.with_suffix(".json")
        if stamp.exists():
            rec=ar.get(stamp)
            assert ar.stamp(f)==rec["sha"] and rec["gap"]==g and rec["slot"]==i
        else:
            torch.cuda.reset_peak_memory_stats()
            t=clock("cuda")
            z=torch.cat([m.rows(a,b,g,c)for a,b,c in zip(h.split(batch),q.split(batch),y.split(batch))])
            assert z.shape==(old.SIZE,m.FEAT+m.EXTRA) and z.isfinite().all()
            sha=save(f,raw=z.cpu().numpy())
            rec=dict(slot=i,group=k,role=role,gap=g,sha=sha,rows=len(z),
                     duration=clock("cuda")-t,peak=torch.cuda.max_memory_allocated(),
                     measurements=digest(h),packet=digest(q),target=digest(y))
            ar.put(stamp,rec)
            del z
        seen.append(rec)
        if k<2 or k%8==7:print("cached",i,role,k,round(clock("cuda")-begin,2),flush=True)
    assert sum(r["rows"]for r in seen)==m.base.SIZE[role]
    ar.put(root/f"{role}.json",seen)


def corpus(home,i,role):
    root=home/CACHE/str(i)
    data=[]
    for k,v in enumerate(ar.get(root/f"{role}.json")):
        assert (v["slot"],v["group"],v["role"])==(i,k,role)
        data.append(torch.as_tensor(ar.load(root/f"{role}_{k}.npz",v["sha"])["raw"],device="cuda"))
    z=torch.cat(data)
    assert z.shape==(m.base.SIZE[role],m.FEAT+m.EXTRA)and torch.isfinite(z).all()
    return z


def run(root,i,home,quick=False):
    global CUTS
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    start=clock("cuda")
    if quick:
        core.CUTS=CUTS=(64,128,256)
        from . import source74 as src
        pieces=[]
        for g in src.l.GAPS:
            h,q,y=src.fetch(home,i,"choice",g,0)
            pieces.append(m.rows(h[:64],q[:64,0],g,y[:64]))
        train=valid=torch.cat(pieces)
    else:
        train=corpus(home,i,"field")
        valid=corpus(home,i,"choice")
    info=dict(slot=i,train=digest(train),valid=digest(valid),rows=[len(train),len(valid)])
    info["prepare"]=clock("cuda")-start
    print("source",i,info,flush=True)
    arms=("Innovation83","Spatial83","Attention83")if quick else ARMS
    for rate in ((1,)if quick else (1,0,2)):
        for k in range(len(arms)):
            arm=arms[(k+i+rate-1)%len(arms)]
            f=tr.make_path(root,i,arm,rate)
            if f.with_suffix(".json").exists():
                assert ar.get(f.with_suffix(".json"))["sha"]==ar.stamp(f.with_suffix(".pt"))
                continue
            purge()
            print("start",i,arm,rate,round(clock("cuda")-start,2),flush=True)
            net,stats,states=core.fit(arm,train,SEED+i,RATES[rate],
                          limit=4. if quick else LIMIT,steps=CUTS[-1],factory=ch.make,loss_fn=m.loss)
            loss={}
            when=clock("cuda")
            for tag,state in states.items():
                net.load_state_dict(state,strict=True)
                if quick:
                    with torch.no_grad():
                        loss[str(tag)]=float(m.loss(net,valid[:512],0.))
                else:loss[str(tag)]=m.evaluate(net,valid)
            checks=clock("cuda")-when
            del net
            sha=save_weights(f.with_suffix(".pt"),states)
            del states
            ar.put(f.with_suffix(".json"),dict(**info,stats=stats,sha=sha,
                                      rate=rate,loss=loss,evaluation=checks))
            print("done",i,arm,rate,stats["used"]["time"],loss[str(CUTS[-1])],
                  round(clock("cuda")-start,2),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    name,slot,path,*quick=sys.argv[1:]
    assert quick in (["build"],["quick"],[])
    if quick==["build"]:
        assert name==CACHE
        configure()
        for part in old.ROLES:build(Path(path),int(slot),part)
        print("end",slot,flush=True)
    else:run(Path(name),int(slot),Path(path),quick==["quick"])
