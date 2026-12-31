"""Balanced physical-unit loss. Each training panel and gap has equal weight."""
from pathlib import Path
import time,sys,numpy as np,torch
from . import data122 as d,policy123 as clock123,convert128 as m
from .registry import ar,table
from .design80 import ctr,rms

SEED=1728718
BATCH=192
GAPS=(14,4)
DEFAULT="H53"
GROUPS=(("Alfven","Plate"),("Cattaneo","ZK"),("Internal","Exchange"),
       ("Thermal",),("Scatter",),("Elastic",),d.CHALLENGE)


def inputs(home,n,g,i,name,clk):
    r=d.get(home,n,g,i)
    if name==DEFAULT:reader=r["history"]
    else:
        stage=int(name[-3:])
        f=home/f"valid{stage}a"/f"{n}_{g}_{clk}_{i}.npz"
        note=ar.get(f.with_suffix(".json"))
        key=ar.stamp(home/f"selected{stage}a"/"weights.json")
        assert note["key"]==key
        reader=torch.from_numpy(ar.load(f,note["sha"])["pred"])[:,:,note["labels"].index(name)]
    features=m.pack(*clock123.join(r,reader))
    size=r["scale"].flatten()
    tgt=r["y"].flatten(0,1)
    return features,tgt,size


def batch(v):
    features,tgt,size=v
    mass=torch.linalg.vector_norm(tgt,dim=-1)*.25
    assert mass.sum()>1.e-24
    # Importance sampling implements sum(error)/sum(signal). Keep zero
    # target mass in the objective, including constant patches.
    signal=(mass+.21*size)
    p=.86*signal/signal.sum()+.14/len(tgt)
    scale=1./(p*mass.sum())
    return (*features,(tgt*scale[:,None]).float(),(size*scale).float()),p


def prepare(data,names,device):
    assert set(names)<=set(d.TRAIN)
    all0=[batch(data[n,g])for n in names for g in GAPS]
    payload,prob=zip(*all0)
    joined=[torch.cat(v).to(device).contiguous()for v in zip(*payload)]
    p=torch.cat(prob)
    assert all(torch.isfinite(t).all()for t in joined)
    return joined,p/p.sum()


def train(data,opt,i,limit=None,rate=.0027,device="cpu",tape=None):
    values,p=data
    torch.manual_seed(SEED+i)
    model=m.Policy(opt).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.032)
    steps=limit or clock123.STEPS[-1]
    generator=torch.Generator().manual_seed(SEED+1500+i)
    if tape is None:
        tape=torch.multinomial(p,steps*BATCH,True,generator=generator).view(steps,BATCH)
    tape=tape.to(device)
    start=time.time()
    for k in range(1,steps+1):
        row=[v.index_select(0,tape[k-1])for v in values]
        value=m.loss(model,row)
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        optimizer.step()
        if k in clock123.STEPS or k==steps:
            assert torch.isfinite(value)
            yield model,k,round(time.time()-start,3)
            start=time.time()


@torch.no_grad()
def evaluate(model,v):
    feat,tgt,scale=v
    out,stat=m.variants(model,feat)
    pred=ctr(out.double())*scale[:,None,None]
    denom=torch.linalg.vector_norm(tgt,dim=-1).sum()
    risk=torch.linalg.vector_norm(pred-tgt[:,None],dim=-1).sum(0)/denom
    assert risk.isfinite().all()and stat.isfinite().all()
    return risk.tolist(),stat.mean(0).tolist()


def run(root,home,index,n,opt,slot,reader,clock):
    torch.set_num_threads(1)
    start=time.time()
    print("started",index,n,opt,slot,reader,clock,flush=True)
    data={(p,g):inputs(home,p,g,slot,reader,clock)for p in d.ALL for g in GAPS}
    grid=[(k,x)for k in range(len(GROUPS))for x in opt.split(",")]
    print("samples",sum(len(r[1])for r in data.values()),flush=True)
    vals=[]
    hints=[]
    for k,x in grid[index::n]:
        src=[p for p in d.TRAIN if p not in GROUPS[k]]
        assert not set(src).intersection(GROUPS[k])
        tape=prepare(data,src,"cpu")
        for model,step,dt in train(tape,x,slot):
            for p in GROUPS[k]:
                for g in GAPS:
                    result,z=evaluate(model,data[p,g])
                    item=dict(panel=p,gap=g,slot=slot,model=x,reader=reader,clock=clock,step=step)
                    assert len(result)==len(m.OPTIONS)
                    for label,err in zip(m.OPTIONS,result):
                        vals.append(dict(**item,arm=label,error=err))
                    hints.append(dict(**item,**dict(zip(m.INFO,z)),time=dt))
            print(k,x,step,result[0],round(time.time()-start,2),flush=True)
    table(root/("eval%d.csv"%index),vals)
    table(root/("stat%d.csv"%index),hints)
    print("end",index,len(vals),flush=True)


if __name__=="__main__":
    job,path,opt,slot,reader,clock,i,n=sys.argv[1:]
    run(Path(job),Path(path),int(i),int(n),opt,int(slot),reader,clock)
