"""Paired policy training. All outcomes on this side come from source fields."""
import sys,random
from pathlib import Path
import torch
from .fork import Clock,prepare,loss,fixed,orders
from .fork_plan import BUDGET,TICKS,READERS,LEARNED,LAYOUTS,INDEX,LENGTH,purchase,PRIMARY
from .budget import fit,configure,digest,purge,clock
from .archive import stamp,get,put
from .schedule import snapshot,validate_record,SEEDS
from .small import old_state
from .policy_fit import restored
from .span_source import History,field,sample
from .span import dataset
from .source import draw
from .evaluate import await_fit


def section(z,j):
    # span.dataset holds frames -1,0 followed by -2,-3,-4,-5,-6 and a label.
    n=len(z)
    dt=z[:,51:52]
    tags=[]
    for l in PRIMARY[2*j:2*j+2]:
        tags.extend((torch.full_like(dt,INDEX[l,0]),dt,torch.ones_like(dt).expand(n,7)))
    return torch.cat([z[:,57:82],z[:,25:50],*tags,z[:,:25],z[:,107:132],z[:,-16:]],1)


@torch.no_grad()
def generate(slot,device,blocks=20,n=128,repeats=10):
    seed=1710310000+slot*1000000
    rows=[]
    for k in range(blocks):
        base=seed+1000*k
        q=field(k+slot,n,base,device)
        for j,l in enumerate(LAYOUTS):
            u=sample(q,l,base+101+j,repeats)
            obs,y,dt=draw(History(l),n*repeats,(5*k+3*j+slot)%16,base+201+j,device)
            v=dataset(obs[:,:,:25],dt*torch.arange(7,device=device),l,y[:,0])
            rows.append(section(torch.stack([u,v],1).flatten(0,1),j))
    bank=torch.cat(rows)
    assert bank.shape==(blocks*len(LAYOUTS)*2*n*repeats,LENGTH+50+16)
    assert torch.isfinite(bank).all()
    return bank


@torch.no_grad()
def paired(net,pool,batch=512):
    def earn(z):
        x=z[:,:LENGTH]
        i=torch.zeros(len(x),device=x.device,dtype=torch.long)
        a=net(purchase(x,z[:,LENGTH:LENGTH+25],i))[:,0]
        b=net(purchase(x,z[:,LENGTH+25:-16],i+1))[:,0]
        return prepare(x,z[:,-16:],a,b)
    bank=torch.cat([earn(z)for z in pool.split(batch)])
    assert torch.isfinite(bank).all() and bank.shape==(len(pool),LENGTH+5)
    return bank


def token(i):return SEEDS[i]+751000


def check(f,k,seed,key):
    q=get(f)
    a,b,c=BUDGET
    validate_record(q,k,seed,c,a,b)
    assert q["bank"]==key and q["sha"]==stamp(f.with_suffix(".pt"))
    assert "A800"in q["gpu"]
    return q["stats"]["draw"]


def one(folder,k,seed,bank,key):
    f=folder/(k+".json")
    a,b,c=BUDGET
    if not f.exists():
        purge()
        print("begin",k,seed,flush=True)
        net,s,states=fit(k,bank,seed,lr=c,limit=a,steps=b,factory=Clock,loss_fn=loss)
        put(f,dict(stats=s,sha=snapshot(f.with_suffix(".pt"),states),bank=key,gpu=torch.cuda.get_device_name()))
        del states,net
    stream=check(f,k,seed,key)
    print("complete",k,seed,flush=True)
    return stream


def policies(home,tick,device):
    defaults=torch.as_tensor(get(home/"bank.json")["fixed"],device=device)
    nets={}
    for k in LEARNED:
        m=Clock(k)
        m.load_state_dict(old_state(home/(k+".pt"),"cpu")[tick])
        nets[k]=m.to(device).eval()
    return nets,defaults


def run(dest,slot,prior,base,device="cuda"):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=27000)
    root=dest/str(slot)
    root.mkdir(exist_ok=True,parents=True)
    start=clock(device)
    samples=generate(slot,device)
    elapsed=clock(device)-start
    source=digest(samples)
    if not (root/"support.json").exists():
        put(root/"support.json",dict(sha=source,rows=len(samples),seconds=elapsed))
    assert get(root/"support.json")["sha"]==source
    print("source",slot,source,elapsed,flush=True)
    jobs=[(k,tick)for k in READERS for tick in TICKS]
    order=random.Random(374221+slot)
    order.shuffle(jobs)
    draws=set()
    for name,tick in jobs:
        folder=root/(name+"_"+tick)
        folder.mkdir(exist_ok=True)
        start=clock(device)
        reader=restored(base,name,slot,tick,device)
        bank=paired(reader,samples)
        actions=fixed(bank)
        elapsed=clock(device)-start
        key=digest(bank)
        ref=stamp(base/"models"/f"{name}_{slot}.pt")
        f=folder/"bank.json"
        meta=dict(support=source,rows=len(bank),sha=key,fixed=actions.tolist(),reader=ref,tick=tick)
        if not f.exists():put(f,dict(**meta,seconds=elapsed))
        assert all(get(f)[k]==v for k,v in meta.items())
        del reader
        print("outcomes",slot,name,tick,elapsed,flush=True)
        items=list(LEARNED)
        order.shuffle(items)
        for k in items:draws.add(one(folder,k,token(slot),bank,key))
        del bank
    assert len(draws)==1
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
