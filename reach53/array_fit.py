"""Eight paired lanes for space-time acquisition. Synthetic training only."""
import sys,random
from pathlib import Path
import numpy as np
import torch
from .archive import get,put,stamp
from .evaluate import await_fit
from .budget import configure,clock,digest,purge,fit
from .schedule import snapshot,validate_record
from .source import SEEDS
from .small import old_state
from .span_fit import restore
from .span_source import field
from .array_plan import GAPS,K,NAMES,analytic,numerical,pay,public,observe
from .array_reader import ArrayReader,ARMS,DECIDE,objective,mixed,lengths
from .array_bend import Switch,outcomes,objective as reward,fixed,select

CLOCKS=("time","fixed")
LEARNERS=("Update","Direct")
STAGE1=(95.,16384,.00093)
STAGE2=(27.,8192,.00054)


def names(items,slot):
    s=list(items)
    random.Random(19765363+slot).shuffle(s)
    return s


@torch.no_grad()
def generate(stage,slot,blocks=12,n=128,repeats=12,device="cuda"):
    assert 0<=slot<8 and stage in (1,2,3) and 0<blocks<=48
    root=1610000000+1000000*stage+slot*100000
    rows=[]
    for k in range(blocks):
        u=field(k+3*slot,n,root+2000*k,device)
        for j,g in enumerate(GAPS):
            seq=root+2000*k+250*(j+1)
            a=numerical(u,g,seq,repeats)
            b=analytic(g,seq+1,n*repeats,(5*k+3*j+slot)%16,device)
            rows.append(torch.stack([a,b],1).flatten(0,1))
    z=torch.cat(rows)
    assert z.shape==(blocks*6*n*repeats,66+27*K)
    if not torch.isfinite(z).all():raise ArithmeticError("invalid source")
    return z


def one(folder,kind,data,token,seed):
    p=folder/(kind+".json")
    pt=p.with_suffix(".pt")
    if kind in ARMS:
        times=STAGE1
        factory,loss=ArrayReader,objective
    else:
        times=STAGE2
        factory,loss=Switch,reward
    budget,steps,lr=times
    if not p.exists():
        purge()
        print("begin",kind,flush=True)
        m,stats,states=fit(kind,data,seed,lr=lr,limit=budget,steps=steps,
                           factory=factory,loss_fn=loss)
        put(p,dict(stats=stats,bank=token,sha=snapshot(pt,states),gpu=torch.cuda.get_device_name()))
        del m,states
    entry=get(p)
    validate_record(entry,kind,seed,lr,budget,steps)
    assert entry["bank"]==token and entry["sha"]==stamp(pt)
    print("complete",kind,flush=True)
    return entry["stats"]["draw"]


def models(folder,kind,tick,device):
    p=folder/(kind+".pt")
    assert get(p.with_suffix(".json"))["sha"]==stamp(p)
    return restore(ArrayReader if kind in ARMS else Switch,kind,old_state(p,"cpu")[tick],device)


def load(folder,tick,reader,device):
    f=folder/(reader+"_"+tick)
    net=models(folder,reader,tick,device)
    policies={k:models(f,k,tick,device)for k in DECIDE}
    v=get(f/"bank.json")
    assert v["reader"]==stamp(folder/(reader+".pt"))
    return net,policies,torch.tensor(v["fixed"],device=device)


@torch.no_grad()
def assess(folder,archive,device):
    with np.load(archive,allow_pickle=False)as q:
        sizes=[len(q[k])for k in q.files]
        tags=q.files
        z=torch.as_tensor(np.concatenate([q[k]for k in tags]),device=device)
    x=public(z)
    truth=z[:,-16:]
    def sums(err):
        a=mixed(err)
        b=lengths(err-err.mean(-1,True))
        c=lengths(err)
        return torch.stack((a,b,c),-1)
    base=sums(truth.double())
    for tick in CLOCKS:
        for proposer in LEARNERS:
            dest=folder/(proposer+"_"+tick)/"development.json"
            if dest.exists():continue
            net,nets,fallback=load(folder,tick,proposer,device)
            choice=select(nets,x,fallback)
            table={}
            for k in ARMS:
                reader=models(folder,k,tick,device)
                rows=[]
                for i in range(K):
                    order=torch.full((len(z),),i,dtype=torch.long,device=device)
                    p=torch.cat([reader(b)for b in pay(z,order).split(384)])
                    rows.append(sums(truth.double()-p.double()))
                values=torch.stack(rows,1)
                assert torch.isfinite(values).all()
                arr={name:values[:,i] for i,name in enumerate(NAMES)}
                # Prefix names. Avoid any collision between a sensor stencil
                # and an internal optimization method.
                arr.update({"policy_"+m:values[torch.arange(len(z),device=device),o]
                            for m,o in choice.items()})
                arr.update(Uniform=values.mean(1),Hindsight=values.min(1).values,Zero=base)
                val=torch.stack(list(arr.values()),1)
                table[k]={t:dict(zip(arr,r.sum(0).tolist()))for t,r in zip(tags,val.split(sizes))}
            hist={m:{t:torch.bincount(r,minlength=K).tolist() for t,r in zip(tags,y.split(sizes))}
                  for m,y in choice.items()}
            put(dest,dict(archive=stamp(archive),stats=table,hist=hist))


def run(dest,slot,prior,archive,device="cuda"):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    if prior is not None:await_fit(prior/f"lane{slot}.log",slot,timeout=32400)
    folder=dest/str(slot)
    folder.mkdir(exist_ok=True,parents=True)
    seed=SEEDS[slot]+283000
    start=clock(device)
    samples=torch.cat([observe(generate(1,i,16,128,16,device),193779+i)for i in range(8)])
    key=digest(samples)
    print("samples",len(samples),key,clock(device)-start,flush=True)
    draws={one(folder,k,samples,key,seed)for k in names(ARMS,slot)}
    assert len(draws)==1
    del samples
    start=clock(device)
    support=generate(2,slot,24,128,8,device)
    signature=digest(support)
    print("policy",len(support),signature,clock(device)-start,flush=True)
    draws=set()
    for proposer in LEARNERS:
        for tick in CLOCKS:
            reader=models(folder,proposer,tick,device)
            f=folder/(proposer+"_"+tick)
            f.mkdir(exist_ok=True)
            start=clock(device)
            bank=outcomes(reader,support)
            defaults=fixed(bank)
            key=digest(bank)
            meta=f/"bank.json"
            obj=dict(reader=stamp(folder/(proposer+".pt")),support=signature,bank=key,
                     fixed=defaults.tolist(),rows=len(bank))
            if not meta.exists():put(meta,dict(**obj,seconds=clock(device)-start))
            else:assert all(get(meta)[k]==v for k,v in obj.items())
            for k in names(DECIDE,slot):
                draws.add(one(f,k,bank,key,seed+9000))
            del reader,bank
    assert len(draws)==1
    del support
    assess(folder,archive,device)
    print("end",slot,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
