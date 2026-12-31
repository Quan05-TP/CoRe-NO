"""Source-only checks of H143. Keep one system group out at a time."""
from pathlib import Path
import time,sys,torch,numpy as np,csv
from . import dev142 as d,batch141 as b,rise143 as m,dev129 as groups
from .registry import table,ar,save
from .design80 import rms,ctr
from .report69 import archive

SEED=1430978
STEPS=(128,384,768)
RATE=.0024
MODES=("Curve","Direct","Squared")
GROUPS=groups.GROUPS


def record(home,i,reader="Current117",clk="time",device="cuda"):
    book={}
    for p in b.TRAIN+b.VALID:
        for g in b.GAPS:
            f,inf,c,size,drift,y=d.data(home,p,g,i,device)
            Y=b.read_legacy(home,i,clk,p,g).to(device)[:,:,b.TEACH.index(reader)]
            batch=m.pack(f,inf,c,size,drift,Y)
            assert all(z.isfinite().all() for z in batch)
            book[p,g]=(*batch,y.flatten(0,1),size.flatten())
    return book


def source(book,names):
    buf=[]
    for p in names:
        assert p in b.TRAIN
        for g in b.GAPS:
            *x,y,s=book[p,g]
            mag=rms(y)
            a=s+.15*mag
            prob=.14/len(y)+.86*(a/a.sum())
            wt=(s/(prob*mag.sum())).float()
            target=(y/s.clamp_min(1.e-28)[:,None]).float()
            buf.append((*x,target,wt,prob))
    *data,probs=[torch.cat(v)for v in zip(*buf)]
    assert all(u.isfinite().all()for u in data)and probs.min()>0.
    return data,probs/probs.sum()


def learn(payload,i,family,steps=STEPS,rate=RATE,seed=SEED):
    values,prob=payload
    torch.manual_seed(seed+i)
    device=prob.device
    model=m.Model(family).to(device)
    gen=torch.Generator().manual_seed(seed+180+i)
    tape=torch.multinomial(prob.cpu(),max(steps)*m.BATCH,True,generator=gen).view(-1,m.BATCH).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.026)
    start=b.clock(device.type)
    for j,ix in enumerate(tape,1):
        *z,y,wt=[v.index_select(0,ix)for v in values]
        loss=model.loss(z,y,wt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.55)
        opt.step()
        if j in steps:
            assert loss.isfinite() and all(v.isfinite().all() for v in model.parameters())
            clock=b.clock(device.type)
            yield model,j,clock-start,tape
            start+=b.clock(device.type)-clock


@torch.no_grad()
def test(model,data):
    *raw,y,scale=data
    zz,info=model.variants(*raw)
    pred=ctr(zz.double())*scale[:,None,None]
    diff=rms(pred-y[:,None])
    assert diff.isfinite().all()
    err=diff.sum(0)/rms(y).sum()
    delta=diff[:,m.NAMES.index("H53")]-diff[:,0]
    active=(info[:,2]>0.)
    return err.tolist(),dict(active=float(active.float().mean()),sample=len(y),
        forecast=float((scale*info[:,0]).sum()/rms(y).sum()),gain=float(delta.sum()/rms(y).sum()),
        alternate=float(info[:,3].mean()),mass=float(rms(y).sum()))


def verify(z):
    _,_,b0,d0,y,scale=z
    target=y.float()/scale.float()[:,None]
    k=len(target)
    direction=d0.double()
    a,c=m.truth(b0.double(),direction,target.double())
    assert a.min()>=-1. and a.max()<=1.
    assert (a.diff(dim=-1).amax()<=.000001)
    curr=(a*a.new_tensor(m.GRID).diff()*c[...,None]).sum(-1)
    seen=rms(target.double()-b0.double())[:,None]-rms(target.double()[:,None]-b0.double()[:,None]-1.25*direction)
    torch.testing.assert_close(curr,seen,atol=2.e-9,rtol=2.e-8)
    return float((curr-seen).abs().max())


def run(root,home,i):
    start=b.timecheck()
    data=record(home,i)
    errs=[]
    for k,z in data.items():errs.append(verify(z))
    print("audit",len(data),max(errs),flush=True)
    results=[]
    for j in (6,4,5,3,0,1,2):
        held=GROUPS[j]
        names=[t for t in b.TRAIN if t not in held]
        payload=source(data,names)
        for mode in MODES:
            for model,step,dt,tape in learn(payload,i,mode):
                for p in held:
                    for g in b.GAPS:
                        lines,meta=test(model,data[p,g])
                        for key,value in zip(m.NAMES,lines):
                            results.append(dict(panel=p,gap=g,method=key,slot=i,family=mode,
                                 step=step,cost=dt,error=value,**meta))
            print(i,j,mode,round(time.monotonic()-start,3),flush=True)
        table(root/f"held{j}_{i}.csv",results)
        results=[]
    print("done",i,flush=True)


def reduce(root,home):
    records=[]
    for i in range(8):
        for j in range(7):
            with (root/f"held{j}_{i}.csv").open()as f:
                data=list(csv.DictReader(f))
                assert set(x["panel"]for x in data)==set(GROUPS[j])
                records.extend(data)
    out=[]
    for family in MODES:
        for step in STEPS:
            for key in m.NAMES:
                row=[]
                for label,items in (("sim",b.dev.SIM),("public",b.dev.REAL),("challenge",b.VALID)):
                    for g in (14,4):
                        x=[v for v in records if v["panel"]in items and v["gap"]==str(g) and v["method"]==key and v["step"]==str(step)and v["family"]==family]
                        assert len(x)==8*len(items)
                        mean=lambda k:np.mean([float(q[k])for q in x])
                        out.append(dict(method=key,family=family,step=step,group=label,gap=g,
                                  error=mean("error"),cost=mean("cost"),active=mean("active"),
                                  forecast=mean("forecast"),gain=mean("gain"),alternate=mean("alternate")))
                        row.append(round(mean("error"),5))
                if key=="Curve" or (step==384 and family=="Curve"):print(family,step,key,*row)
    table(root/"mean.csv",out)
    table(root/"full.csv",records)
    archive(home,root,["mean.csv","full.csv"],"pack143_")


if __name__=="__main__":
    job,home,i=sys.argv[1:]
    if i=="summary":reduce(Path(job),Path(home))
    else:run(Path(job),Path(home),int(i))
