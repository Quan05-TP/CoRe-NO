"""Development-only acquisition test with a common frozen reader and simulations."""
import sys
from pathlib import Path
import torch
import numpy as np
from . import archive as ar
from .aperture import GAPS,NAMES,N
from .aperture_fit import CLOCKS
from .budget import configure,fit,purge,digest,clock
from .choice import POLICY,ARMS,objective,build,LENGTH
from .disjoint import pack,Support
from .disjoint_check import SPLIT,TIME,UPDATES,LR
from . import disjoint_source as w,medium_source as m
from .evaluate import await_fit
from .frontier_fit import balanced
from .frontier_policy import trial,OFFSET,L
from .frontier_train import reader,restore
from .frontier_forecast import DESIGN
from .frontier_data import PANELS
from .frontier_score import CONTRAST
from .horizon_forecast import inputs
from .horizon_policy import source_rule
from .horizon_report import table,mean,grouped
from .schedule import validate_record,snapshot
from .span_score import rows

COST=16.
STEPS=8192
NOMINEE="FullSlope"
RULE="SplitRoot"
SEEDS=(890571,890587,890593,890597,890609,890627,890639,890653)
KEYS=("error","matched","full","even","angular","dense","back","long","old")


def strata(device):
    # Simulation regimes only. They cannot be passed to the deployment policy.
    def stream(labels,blocks,n):
        return torch.tensor(labels,device=device).repeat(blocks//len(labels)).repeat_interleave(n).repeat(8)
    a=stream([0,0,1,2,2,3,3,2],w.BLOCKS,3*w.SAMPLES*w.COPIES)
    assert m.TRAJ==m.WALL
    b=stream([0,1,0,2,2]*m.BANDS+[3],5*m.BANDS+1,m.TRAJ*3*m.REPEAT)
    return torch.cat([a,b])


class Calibrated(torch.nn.Module):
    def __init__(self,net,adj):
        super().__init__()
        self.net=net
        self.adj=adj

    def forward(self,p):
        f,b,dc,unit=pack(p,self.net)
        return (dc+self.adj(f,b))*unit


def load(root,slot,tick):
    net,r=reader((root/"rays54a",root/"reader54a"),NOMINEE,slot,tick)
    f=root/"fcheck55a"/"Wide"/tick/NOMINEE/str(slot)/(RULE+".json")
    p=ar.get(f)
    validate_record(p,RULE,728140+slot*123,LR,TIME,UPDATES)
    assert ar.stamp(f.with_suffix(".pt"))==p["file"]and p["proposer"]==r["file"]
    return Calibrated(net,restore(Support(RULE),f,tick)).eval(),(p["file"],r["file"])


@torch.no_grad()
def values(data,stratum,net):
    pay=torch.cat([trial(x,net)for x in data.split(1536)])
    v=torch.cat((data[:,:LENGTH],stratum[:,None].float(),pay),1)
    assert v.shape==(len(data),OFFSET+L+N)and torch.isfinite(v).all()
    return v


def released(root):
    manifest=root/"split54a"/"manifest.json"
    assert ar.stamp(manifest)==SPLIT
    mm=ar.get(manifest)
    views=[]
    for p in PANELS:
        pilot,extras,signature=inputs(root/"pilot54a",root/"extra54a",p,DESIGN)
        meta=mm["panels"][p]
        assert signature==meta["extra"]
        sol=ar.load(root/"answer54a"/(p+".npz"),meta["answer"])
        for i,g in enumerate(GAPS):
            arrays=(pilot[i],extras[i].reshape(len(pilot[i]),-1),sol["y"])
            views.append((p,g,torch.from_numpy(np.concatenate(arrays,1).astype("f")).cuda()))
    return views


@torch.no_grad()
def evaluate(net,models,constant,dev):
    from .aperture_source import choose
    from .horizon_reduce import raw
    out=[]
    for p,g,arr in dev:
        n=len(arr)
        # No simulator labels or station index beyond the 27-value pilot and geometry.
        q=arr[:,:LENGTH].clone()
        action=torch.stack([models[k](q)for k in POLICY],1)
        ids=torch.arange(N,device=q.device)[None].expand(n,-1)
        a=torch.cat((action,ids,constant[q[:,27].long(),None]),1)
        assert a.shape==(n,len(POLICY)+N+1)
        pred=torch.stack([torch.cat([net(b)for b in choose(arr,c).split(1536)])for c in ids.unbind(1)],1)
        y=arr[:,-16:].double()
        y0=raw(y).mean(0)
        err=raw(y[:,None]-pred.double())/y0
        freq=torch.nn.functional.one_hot(a,N).double().mean(0)
        matched=freq@err.mean(0)
        actual=err[torch.arange(n,device=q.device)[:,None],a].mean(0)
        assert torch.allclose(matched[len(POLICY):],actual[len(POLICY):])
        v=torch.cat((actual[:,:1],matched[:,:1],actual[:,1:],freq),1)
        assert torch.isfinite(v).all()and v.shape[1]==len(KEYS)
        for name,row in zip(POLICY+NAMES+("Source",),v.cpu().numpy()):
            out.append(dict(panel=p,gap=g,policy=name,**dict(zip(KEYS,row))))
    return out


def run(home,slot,root):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(root/"shell55a"/f"lane{slot}.log",slot,timeout=6800)
    torch.cuda.set_per_process_memory_fraction(.58)
    data=torch.cat([w.bank(root/"src55a",2),m.bank(root/"medium55a",2)])
    src=digest(data)
    env=strata(data.device)
    assert len(env)==len(data)
    dev=released(root)
    seed=SEEDS[slot]
    opts=dict(factory=build,loss_fn=objective,lr=LR)
    for tick in CLOCKS[::1 if slot%2==0 else -1]:
        t=clock("cuda")
        net,proof=load(root,slot,tick)
        z=values(data,env,net)
        prior=source_rule(z)
        stamp=digest(z)
        setup=clock("cuda")-t
        print("prepared",tick,stamp,setup,prior.tolist(),flush=True)
        where=home/tick/str(slot)
        where.mkdir(parents=True,exist_ok=True)
        fit(POLICY[0],z,841275,limit=6.,steps=128,**opts)
        draw=None
        policies={}
        for name in balanced(POLICY,slot):
            purge()
            f=where/(name+".json")
            if not f.exists():
                a,s,state=fit(name,z,seed,limit=COST,steps=STEPS,**opts)
                ar.put(f,dict(slot=slot,source=src,trial=stamp,prep=setup,reader=proof,stats=s,
                              file=snapshot(f.with_suffix(".pt"),state)))
                del a,state
            doc=ar.get(f)
            validate_record(doc,name,seed,LR,COST,STEPS)
            assert doc["source"]==src and doc["reader"]==list(proof) and doc["trial"]==stamp
            assert doc["file"]==ar.stamp(f.with_suffix(".pt"))
            if draw is None:draw=doc["stats"]["draw"]
            assert doc["stats"]["draw"]==draw
            policies[name]=restore(build(name),f,tick)
            print("checked",tick,name,flush=True)
        rec=[dict(slot=slot,clock=tick,**r)for r in evaluate(net,policies,prior,dev)]
        path=home/f"result_{slot}_{tick}.csv"
        rows(path,rec)
        ar.put(path.with_suffix(".json"),dict(sha=ar.stamp(path),rule=prior.tolist(),trial=stamp))
        print("tested",tick,slot,flush=True)
        del z,net,policies
    print("end",slot,flush=True)


def collect(home):
    data=[]
    for i in range(8):
        await_fit(home/f"lane{i}.log",i,timeout=12000)
        for tick in CLOCKS:
            f=home/f"result_{i}_{tick}.json"
            data.extend(table(home,f.stem,ar.get(f)["sha"]))
    scores=[]
    for label,items in grouped(data,("clock","policy","panel","gap")):
        assert len(items)==8 and {int(d["slot"])for d in items}==set(range(8))
        scores.append(dict(**label,**mean(items,KEYS)))
    macro=[]
    for label,items in grouped(data,("clock","policy","gap")):
        a={p:mean([d for d in items if d["panel"]==p],KEYS) for p in PANELS}
        assert len(items)==40
        vals={k:sum(a[p][k]*v for p,v in zip(PANELS,CONTRAST["Macro"]))for k in KEYS}
        macro.append(dict(**label,**vals))
    rows(home/"scores.csv",scores)
    rows(home/"macro.csv",macro)
    rows(home/"all.csv",data)
    ar.put(home/"summary.json",dict(sha=ar.stamp(home/"scores.csv"),macro=ar.stamp(home/"macro.csv"),
                                     all=ar.stamp(home/"all.csv"),purpose="development",split=SPLIT))
    print("complete",len(data),flush=True)


if __name__=="__main__":
    a,b,c=sys.argv[1:]
    if b=="collect":collect(Path(a))
    else:run(Path(a),int(b),Path(c))
