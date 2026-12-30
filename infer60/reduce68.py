"""Open the H68 labels only after verification of the public prediction seal.

A run is the smallest unit ever exported for bootstrap aggregation. No
predictions, individual readings or raw labels are released in the report.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure
from .ledger68 import (ar,save,table,thefile,split,sealed,pick,tag,plans,RUNS,GRID,NAMES,N,
        FORE,RED,MODEL,STRATEGY,COUNTS,TICKS,HISTORY,PRIMARY,LEARN,TRAINED)
from .forecast68 import frames,inputs,extended,CHANNELS
from .support68 import READOUT,EXPOSURES,EXT_FIELDS
from .adapt68 import METHODS,DECISIONS
from .reduce import cost,norm,center

PACK="Packet"
PAST="History"
TRACKS=(PACK,PAST)
TAIL=("Uniform","Matched","Hindsight")
COMMON=("Gradient","AKR","Trace","Zero","Interleave","ProfileMedian","OneSweep",
        "MaskedFNO","Senseiver","DeepONet","SHRED","NoSideTest","NoCorrection","CrossFace","NoVectorStep","MeanShell")


def books(track):
    if track==PACK:return MODEL,STRATEGY
    if track==PAST:return READOUT,EXPOSURES
    raise ValueError(track)


def labels(home,reg,p,g):
    k=tag(g,p)
    doc=ar.load(thefile(home/"answer68a",k),reg[k]["answer"])
    y=doc["v"]
    assert set(doc)=={"v"} and y.shape==(COUNTS[p],16) and y.dtype==np.float64
    assert np.isfinite(y).all()
    return y


def risks(x,y,act,runs,track):
    m,a=books(track)
    b=len(x)
    assert x.shape==(b,len(m),N,16) and act.shape==(b,len(a)) and b%runs==0
    assert torch.equal(act[:,[a.index(k)for k in NAMES]],torch.arange(N,device=x.device)[None].expand(b,N))
    origin=cost(y)
    e=cost(x-y[:,None,None])
    assert e.isfinite().all()
    torch.testing.assert_close(e[:,m.index("Zero")],origin[:,None].expand(-1,N,2))
    if track==PAST:
        torch.testing.assert_close(e[:,m.index("NoHistory")],e[:,m.index(PRIMARY)],rtol=1.e-9,atol=1.e-12)
    onehot=torch.nn.functional.one_hot(act[:,0],N).double()
    f=e[:,0]
    selected=f.gather(1,act[:,:,None].expand(-1,-1,2))
    rand=(f*onehot.mean(0)[None,:,None]).sum(1)
    decision=torch.cat((selected,torch.stack([f.mean(1),rand,f.amin(1)],1)),1)
    def agg(z):return z.reshape(runs,b//runs,*z.shape[1:]).sum(1)
    chunks=[]
    for part in e.split(12,1):
        chunks.append(agg(part.gather(2,act[:,None,:,None].expand(-1,part.size(1),-1,2))))
    paid=e[torch.arange(b,device=x.device),:,act[:,0]]
    red=dict(grid=torch.cat(chunks,1),decision=agg(decision),target=agg(origin),
             frequency=agg(onehot),fixed=agg(f))
    torch.testing.assert_close(red["grid"][:,0],red["decision"][:,:len(a)])
    torch.testing.assert_close(red["grid"][:,:,0],agg(paid))
    return e,paid,red


def ratio(num,den):
    if float(den)==0.:return ""
    return float(num/den)


def diagnose(ctx,x,y,act,e,paid,q,value):
    track=ctx["track"]
    m,keys=books(track)
    fields=CHANNELS if track==PACK else EXT_FIELDS
    assert q.shape==(len(x),N,len(fields))and value.shape==(len(x),N)
    assert q.isfinite().all() and value.isfinite().all()
    idx=torch.arange(len(y),device=y.device)
    a=act[:,0]
    z=cost(y)[:,0]
    mag=z.sum()
    loss=paid[:,0,0]
    v=e[:,0,:,0]
    c=center(x[idx,0,a])
    cos=(c*center(y)).mean(-1)/(norm(c)*z).clamp_min(1.e-100)
    flag=z>loss
    any_better=z>v.amin(1)
    forecast=value[idx,a]
    anchor=paid[:,m.index("Gradient"),0]
    previous=paid[:,m.index(PRIMARY if track==PAST else "MeanShell"),0]
    def rel(d):return ratio(d.sum(),mag)
    def avg(d):return float(d.double().mean())
    def col(field):return q[idx,a,fields.index(field)]
    info=dict(**ctx,n=len(z),target=float(mag),zeros=int((z==0).sum()),
          error=rel(loss),base=rel(anchor),previous=rel(previous),positive=rel((z-loss).relu()),
          negative=rel((loss-z).relu()),help=rel((previous-loss).relu()),harm=rel((loss-previous).relu()),
          cos=avg(cos),amplitude=rel(norm(c)),windows_with_gain=avg(flag),
          any_better=avg(any_better),best_or_flat=rel(torch.minimum(z,v.amin(1))),
          lower=rel(v.amin(1)),fixed=ratio(v.sum(0).amin(),mag),pre_gain_rate=avg(forecast>0.),
          pre_stop=rel(torch.where(forecast>0.,loss,z)),pre_missed=avg((forecast<=0.)&flag),
          pre_bad=avg((forecast>0.)&(~flag)),full_target=float(norm(y).sum()))
    features=[("estimated_value",forecast)]
    if track==PACK:
        features.extend((k,col(k))for k in ("chance","ratio","novel","curve","gain","size","orthogonal"))
        gate=col("ratio")>.5
    else:
        features.extend((k,col(k))for k in EXT_FIELDS)
        gate=col("recoverable")>.05
    info.update(post_gain_rate=avg(gate),post_stop=rel(torch.where(gate,loss,z)),
          post_bad=avg(gate&(~flag)),post_missed=avg((~gate)&flag))
    summary=[]
    for key,r in features:
        # Equal-count reliability diagnostics, with ties kept together.
        ticks=torch.quantile(r,r.new_tensor([.2,.4,.6,.8]))
        bins=torch.bucketize(r.contiguous(),ticks)
        for j in range(5):
            u=bins==j
            total=lambda val:float(val[u].sum())
            summary.append(dict(**ctx,feature=key,bin=j,n=int(u.sum()),estimate=total(r),
                target=total(z),error=total(loss),base=total(anchor),previous=total(previous),
                positive=total((z-loss).relu()),negative=total((loss-z).relu()),wins=total(flag)))
    plans=[]
    for k,key in enumerate(keys):
        choice=act[:,k]
        f=torch.nn.functional.one_hot(choice,N).double().mean(0)
        actual=v[idx,choice]
        match=(v*f[None]).sum(1)
        plans.append(dict(**ctx,policy=key,actual=rel(actual),matched=rel(match),
              net=rel(match-actual),help=rel((match-actual).relu()),harm=rel((actual-match).relu()),
              optimal=avg(actual==v.amin(1)),**{name:float(f[j])for j,name in enumerate(NAMES)}))
    return info,summary,plans

def slices(ctx,y,paid):
    """Counts and additive errors for whole registered time slices."""
    p=ctx["panel"]
    m,_=books(ctx["track"])
    times=GRID[p][2]
    n=len(y)//len(times)
    keys=tuple(dict.fromkeys((m[0],PRIMARY,*COMMON)))
    err=paid[:,[m.index(k)for k in keys]].unflatten(0,(n,len(times))).sum(0).cpu().numpy()
    mag=cost(y).unflatten(0,(n,len(times))).sum(0).cpu().numpy()
    for j,t in enumerate(times):
        for a,k in enumerate(keys):
            yield dict(**ctx,end=t,method=k,n=n,target=mag[j,0],full_target=mag[j,1],
                   error=err[j,a,0],full_error=err[j,a,1])


def block_key(track,t,p,g):return track+t+tag(g,p)


@torch.no_grad()
def run(home,dst,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    doc,lock=sealed(home,key)
    reg=split(home)
    files={}
    folder=dst/str(slot)
    records={k:[]for k in ("diagnostics","bins","plans","strata")}
    def tt(v,dtype=torch.double):return torch.as_tensor(v,device="cuda",dtype=dtype)
    for p,g in plans():
        id_=tag(g,p)
        y=tt(labels(home,reg,p,g))
        inputs_raw,scale=inputs(home,p,g,reg)
        assert ar.sha(scale.tobytes())==doc["units"][id_]
        s=tt(scale)
        for t in TICKS:
            orders=pick(home,lock,slot,t,g,p)
            raw,q=frames(home,p,g,slot,t,doc)
            x=tt(np.stack([raw[k]for k in MODEL],1))*s[:,None]
            act=tt(orders["picks"],torch.long)
            val=tt(orders["benefit"][:,:N])
            del raw
            for track in (TRACKS if p in HISTORY else (PACK,)):
                if track==PAST:
                    extra,q=extended(home,p,g,slot,t,doc)
                    x=torch.cat((tt(extra).transpose(1,2),x),1)
                    act=torch.cat((tt(orders["exterior"],torch.long),act),1)
                    val=tt(orders["gains"])
                    del extra
                e,paid,block=risks(x,y,act,RUNS[p],track)
                ctx=dict(track=track,clock=t,gap=g,panel=p,slot=slot)
                info,bins,choices=diagnose(ctx,x,y,act,e,paid,tt(q),val)
                for f,rows in zip(records,([info],bins,choices,slices(ctx,y,paid))):
                    records[f].extend(rows)
                name=block_key(track,t,p,g)
                files[name]=save(thefile(folder,name),**{k:v.cpu().numpy()for k,v in block.items()})
                del block,e,paid,q
                print("complete",slot,track,t,g,p,flush=True)
            del x
    assert len(files)==24
    extra={}
    for f,rows in records.items():
        path=folder/(f+".csv")
        table(path,rows)
        extra[f]=ar.stamp(path)
    ar.put(folder/"proof.json",dict(seal=key,slot=slot,files=files,extras=extra))
    print("end",slot,flush=True)


def load(home,slot,t,g,p,key,track):
    folder=home/RED/str(slot)
    q=ar.get(folder/"proof.json")
    assert q["slot"]==slot and q["seal"]==key
    k=block_key(track,t,p,g)
    return ar.load(thefile(folder,k),q["files"][k])


if __name__=="__main__":
    job,i,root,key=sys.argv[1:]
    assert job==RED
    run(Path(root),Path(job),int(i),key)
