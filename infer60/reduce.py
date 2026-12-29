"""Release 3. Check the immutable prediction inventory before scoring."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reach53.budget import configure
from .registry import (PANELS,STEMS,CHOICES,ACTIONS,N,READERS,LINEAR,PRIMARY,MAIN,
     NAMES,RED,valid,sealed,thefile,gaps,ar,TICKS,table,save)
from .forecast import get,FIELD
from .orders import decision

# Two adaptive decisions and every fixed replay are distinguishable.
TRACKS=("paid",)+NAMES


def norm(x):return x.square().mean(-1).sqrt()


def center(x):return x-x.mean(-1,True)


def cost(x):
    return torch.stack([norm(center(x)),norm(x)],-1)


def choose(x,actions):
    # x gap x example x action x K, actions gap x example x selector.
    return x.gather(2,actions[:,:,:,None].expand(-1,-1,-1,x.shape[3]))


def raw(home,key,p):
    info=valid(home,key)[p]
    data=ar.load(thefile(home/"answer60a",p),info["answer"])
    assert set(data)=={"y","pitch","era","cluster"}
    assert data["y"].shape==(info["windows"],16)
    per=300 if p=="Maxwell" else 54
    assert np.array_equal(data["cluster"],np.arange(info["groups"]).repeat(per))
    return data


def calibrate(y,pred,diagnostics):
    # y [1,b,16], pred [g,b,16], stats [g,b,n].
    y=center(y)
    pred=center(pred)
    truth=norm(y).expand_as(pred[:,:,0])
    error=norm(y-pred)
    mag=norm(pred)
    gain=truth-error
    ok=(error<truth).double()
    aligned=((y*pred).mean(-1)>0).double()
    ratio=(y*pred).mean(-1)/(mag*truth).clamp_min(1.e-32)
    index=diagnostics[:,:,FIELD.index("p_improve")]
    active=(mag>1.e-8*truth.clamp_min(1.e-20)).double()
    # Finite probability reliability data. Include zero-output cases.
    return torch.stack([truth,error,mag,gain,ok,aligned,ratio,index,active,
                        (index-ok).square()],2)


def helpful(f):
    x=np.asarray(f,float)
    assert np.isfinite(x).all()
    return x


def summary(stats,tags,p,slot,tick):
    rows=[]
    for i,g in enumerate(gaps(p)):
        q=stats[i]
        truth,err,mag,gain,win,align,cos,pr,active,brier=q.T
        strata=np.floor(pr.clip(0,1)*10.).astype(int).clip(max=9)
        base=dict(panel=p,seed=slot,tick=tick,gap=g)
        values=dict(cases=len(pr),wins=win.mean(),active=active.mean(),dot_positive=align.mean(),
             cosine=cos.mean(),probability=pr.mean(),brier=brier.mean(),
             brier_half=((win-.5)**2).mean(),magnitude=mag.sum()/max(1.e-25,truth.sum()),
             relative=err.sum()/max(1.e-25,truth.sum()))
        ece=0.
        for j in range(10):
            keep=strata==j
            if keep.any():
                ece+=abs(pr[keep].mean()-win[keep].mean())*keep.mean()
                rows.append(dict(**base,kind="bin",k=j,n=int(keep.sum()),prob=pr[keep].mean(),
                            success=win[keep].mean(),gain=gain[keep].sum(),truth=truth[keep].sum()))
        values["ece"]=ece
        for idx,name in enumerate(FIELD):values["mean_"+name]=tags[i,:,idx].mean()
        order=np.argsort(-pr,kind="stable")
        for k in (10,25,50,75,90):
            pick=order[:int(len(order)*k/100)]
            values[f"ratio{k}"]=err[pick].sum()/max(1.e-25,truth[pick].sum())
            values[f"gain{k}"]=gain[pick].sum()/max(1.e-25,truth.sum())
        yield dict(**base,**values),rows
        rows=[]


@torch.no_grad()
def reduce(home,rec,lock,p,slot,tick,dev="cuda"):
    arrays=raw(home,rec["split"],p)
    y=torch.as_tensor(arrays.pop("y"),device=dev,dtype=torch.double)
    ans=cost(y)
    z=decision(home,lock,tick,slot,p)
    actions=torch.as_tensor(z["choice"],device=dev,dtype=torch.long)
    a=actions[:,:,:1]
    assert tuple(actions.shape)==(len(gaps(p)),len(y),len(CHOICES))
    # Set of eligible full-composition competitors. Keep per-record
    # summaries over the Cartesian product at the primary distance.
    best=None
    full=[]
    align=[]
    native=[]
    joint=[]
    bins=[]
    cal=[]
    oracle=None
    net_errors=None
    for i,name in enumerate(READERS):
        content=get(home,rec,slot,tick,name,p)
        pred=torch.as_tensor(content["pred"],device=dev,dtype=torch.double)
        assert tuple(pred.shape)==(len(gaps(p)),len(y),N,16)
        errors=cost(pred-y[None,:,None,:])
        paired=choose(errors,a)
        full.append(torch.cat([paired,errors],2))
        if p in STEMS:
            j=gaps(p).index(14)
            line=choose(errors[j:j+1],actions[j:j+1])[0]
            # rows from one trajectory stay contiguous in the source.
            joint.append(line.reshape(-1,54,len(CHOICES),2).sum(1))
        if name==PRIMARY:
            diagnostics=torch.as_tensor(content["diagnostics"],device=dev,dtype=torch.double)
            tags=choose(diagnostics,a).squeeze(2)
            stats=calibrate(y[None],choose(pred,a).squeeze(2),tags)
            for item,part in summary(stats.cpu().numpy(),tags.cpu().numpy(),p,slot,tick):
                cal.append(item)
                bins.extend(part)
            net_errors=errors
            picked=choose(errors,actions)
            freq=torch.nn.functional.one_hot(a[:,:,0],N).double()
            shuffled=(freq.mean(1,True)[:,:,:,None]*errors).sum(2,True)
            # Hindsight is the most favorable attainable per-example
            # choice, separately per metric, for diagnosis only.
            policies=torch.cat([picked,errors.mean(2,True),shuffled,errors.amin(2,True)],2)
            assert torch.equal(policies[:,:,0],paired[:,:,0])
        if name in LINEAR and p=="Maxwell":
            val=torch.as_tensor(content["native"],device=dev,dtype=torch.double)
            assert val.shape==pred.shape
            native.append(choose(cost(val-y[None,:,None]),a).squeeze(2))
    # No per-row crossover between methods. Col 0 and col 1 of the last
    # axis of costs measure centered and uncentered error respectively.
    reader=torch.stack(full,3)
    assert torch.equal(reader[:,:,:,0][:,:,0],policies[:,:,0])
    assert torch.equal(reader[:,:,1:,0],net_errors)
    assert torch.equal(reader[:,:,1,0],policies[:,:,CHOICES.index("Even")])
    assert torch.allclose(reader[:,:,:,READERS.index("Zero")],ans[None,:,None])
    vals=dict(reader=reader,policy=policies,frequency=freq,target=ans)
    if joint:
        vals["joint"]=torch.stack(joint,1)
        assert torch.allclose(vals["joint"][:,0,0],reader[-1,:,0,0].reshape(-1,54,2).sum(1))
    if native:vals["native"]=torch.stack(native,2)
    assert all(torch.isfinite(x).all()for x in vals.values())
    return dict(arrays,**{k:v.cpu().numpy()for k,v in vals.items()}),cal,bins


def run(home,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    rec,lock=sealed(home,key)
    dest=home/RED
    for tick in TICKS:
        path=dest/tick/str(slot)
        checks={}
        timings=[]
        cal=[]
        bins=[]
        for p in PANELS:
            begin=time.monotonic()
            arrays,c,b=reduce(home,rec,lock,p,slot,tick)
            checks[p]=save(thefile(path,p),**arrays)
            cal.extend(c)
            bins.extend(b)
            print("complete",slot,tick,p,round(time.monotonic()-begin,2),flush=True)
            del arrays
        table(path/"calibration.csv",cal)
        table(path/"bins.csv",bins)
        ar.put(path/"unit.json",dict(seal=key,cost=checks,
                   calibration=ar.stamp(path/"calibration.csv"),bins=ar.stamp(path/"bins.csv")))
    print("end",slot,flush=True)


if __name__=="__main__":
    dest,slot,root,key=sys.argv[1:]
    assert dest==RED
    run(Path(root),int(slot),key)
