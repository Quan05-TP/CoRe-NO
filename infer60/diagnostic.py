"""Pre-specified old-panel and constructed-physics replay, outside the new score.

No loader in this module receives the H60 public archive names. Scores on the
old seven panels are exploratory because they informed previous designs.
"""
from pathlib import Path
import sys,time
import numpy as np
import torch
from scipy.special import ndtr
from reach53 import archive as ar
from reach53.aperture import N,GAPS,design,NAMES
from reach53.gradient_data import PANELS as HISTORY
from reach53.horizon_forecast import references,packets
from reach53.budget import configure,purge
from .challenge import TAGS,WORLDS,CASES,SIGMA,norm
from .train_policy import policies
from .registry import ACQ,SOLVER,CTRL,PRIMARY,MAIN,ARMS,CONTROL,TICKS,table
from .decision import decide,ORDERS
from .fit import load
from .orders import initial
from .forecast import extract,group_matrix,FIELD
from .stage import join

SUBSET=(PRIMARY,"NoGenerator","NoRay","NoAnchor","FixedSlope","Gradient",
        "NoReject","RawPlane","OneSweep","MeanShell","OddGraph","MaskedFNO",
        "DeepONet","Position","Senseiver","SHRED")
LINEAR=("Trace","TraceJ0","AKR","Kriging","Adaptive","Zero")
ALL=SUBSET+LINEAR


def centered(x):return x-x.mean(-1,keepdims=True)


def refetch(home,p):
    doc=ar.get(home/"split59a"/"manifest.json")["panels"][p]
    xs=[]
    for part,key in (("pilot","x"),("extra","x"),("answer","y")):
        values=ar.load(home/(part+"59a")/(p+".npz"),doc[part])
        xs.append(values[key])
    v=packets(*xs[:2]).reshape(3,len(xs[2]),N,77)
    return xs[0],v,xs[2].astype("d")


def read_control(home,tag,g):
    arrays=[]
    for i in range(8):
        p=home/"proof60a"/f"{tag}_{g}_{i}.npz"
        key=ar.get(p.with_suffix(".json"))["sha"]
        arrays.append(ar.load(p,key))
    d={k:np.concatenate([a[k]for a in arrays])for k in arrays[0]}
    assert d["x"].shape==(CASES,len(WORLDS),2,N,75)
    assert (d["x"][:,1,0]==d["x"][:,1,1]).all()
    assert (d["x"][:,1:,0,:,:27]==d["x"][:,1:,1,:,:27]).all()
    return d


def pack(x,g):
    n=len(x)
    q=initial(x[:,0,:27],g)
    result=np.empty((n,N,77),"f")
    result[:,:,:75]=x
    result[:,:,75]=GAPS.index(g)*6+np.arange(6)[None]
    result[:,:,76]=1.
    return q,result


def load_worlds(home):
    worlds={}
    for p in HISTORY:
        q,v,y=refetch(home,p)
        for i,g in enumerate(GAPS):
            worlds[(p,g)]=(q[i],v[i],y,None)
    for tag in TAGS:
        for g in GAPS:
            d=read_control(home,tag,g)
            q,v=pack(d["x"].reshape(-1,N,75),g)
            # Metadata are never input to the selector or reader.
            worlds[(tag,g)]=(q,v,d["y"].astype("d"),d["truth"])
    return worlds


def analytic(home,folder,slot):
    configure()
    worlds=load_worlds(home)
    tasks=list(worlds)
    for k,(p,g)in enumerate(tasks):
        if k%8!=slot:continue
        _,v,_,_=worlds[p,g]
        pred=np.empty((len(v),N,len(LINEAR),16),"f")
        for a,plan in enumerate(design(g)):
            z=references(v[:,a,:75],plan)
            pred[:,a]=np.stack([z[m] for m in LINEAR],1)
        path=folder/f"{p}_{g}.npz"
        sha=ar.pack(path,pred=pred)
        ar.put(path.with_suffix(".json"),dict(sha=sha,tag=p,gap=g))
        print("complete",slot,p,g,flush=True)
    print("end",slot,flush=True)


def pair_record(tag,g,tick,slot,method,y,f,c,stats,score):
    # f [case,kind,sign,action,16]. A uses no answer. B privileges knowledge
    # of the dictionary and makes the sign as separable as possible.
    a=c.reshape(CASES,len(WORLDS),2)
    assert np.all(a[:,1:,0]==a[:,1:,1])
    y=centered(y)
    f=centered(f.astype("d"))
    rows=[]
    at=np.arange(CASES)
    for i,world in enumerate(WORLDS):
        both=y[:,i]
        truth=both[:,0]
        total=norm(truth).sum()
        assert np.all(both[:,0]==-both[:,1]) and total>0.
        details=[("pilot",a[:,i,0],a[:,i,1])]
        if i in (2,3):
            reveal=stats[:,10:16].argmax(1)
            details.append(("separate",reveal,reveal))
            weakest=stats[:,10:16].argmin(1)
            details.append(("weak",weakest,weakest))
        for view,u,v in details:
            plus,minus=f[at,i,0,u],f[at,i,1,v]
            delta=.5*(plus-minus)
            if i==1:
                assert np.max(np.abs(delta))<2.e-5
            est=.5*(norm(plus-truth)+norm(minus+truth)).sum()/total
            signed=norm(delta-truth).sum()/total
            amp=norm(delta).sum()/total
            alignment=((truth*delta).mean(1)/norm(truth).clip(min=1.e-24)).sum()/total
            info=0.
            if i==1:info=1.
            if i==3:info=(norm(truth)*stats[at,16+u]).sum()/total
            if i==2:info=(norm(truth)*(stats[at,10+u]<1.e-11)).sum()/total
            # No closed-form claim under the ordinary random panel.
            if i==0:info=-1.
            chosen=stats[at,4+u]
            residual=chosen.sum()/max(1.e-28,stats[:,1].sum())
            potential=(stats[:,4:10].min(1).sum()/max(1.e-28,stats[:,1].sum()))
            chance=-1.
            if score is not None:
                chance=.5*(score[at,i,0,u]+score[at,i,1,v]).mean()
            rows.append(dict(tag=tag,gap=g,clock=tick,seed=slot,method=method,
                   kind=world,view=view,risk=est,signed_risk=signed,amplitude=amp,
                   alignment=alignment,known_sign_risk=info,residual_ratio=residual,
                   best_residual_ratio=potential,reported_useful=chance,
                   sensitivity=float(np.max(np.abs(delta))),true_rms=total/CASES))
    return rows


def historical(p,g,tick,slot,method,y,f,c):
    at=np.arange(len(y))
    y=y.astype("d")
    f=f.astype("d")
    u=norm(centered(y)).sum()
    v=norm(y).sum()
    err=f-y[:,None]
    loss=norm(centered(err))
    full=norm(err)
    rows=[]
    for name,choice in ((MAIN,c),("Even",np.zeros(len(c),int))):
        freq=np.bincount(choice,minlength=N)/len(c)
        rows.append(dict(panel=p,gap=g,clock=tick,seed=slot,method=method,policy=name,
                   risk=loss[at,choice].sum()/u,full=full[at,choice].sum()/v,
                   matched=loss.sum(0)@freq/u,best_fixed=loss.sum(0).min()/u))
    return rows

@torch.no_grad()
def run(home,folder,slot):
    join(home/ACQ,slot)
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.65)
    worlds=load_worlds(home)
    directory=home/"analyticProof60a"
    pair=[]
    history=[]
    for tick in TICKS:
        models,rule=policies(home/ACQ,slot,tick)
        choice={}
        for k,(q,v,y,stats)in worlds.items():
            if stats is not None:
                assert (q.reshape(CASES,4,2,29)[:,1:,0]==q.reshape(CASES,4,2,29)[:,1:,1]).all()
            choice[k]=decide(models,torch.tensor(q,device="cuda").float(),rule)[0][:,0].cpu().numpy()
        del models
        for name in ALL:
            purge()
            if name in SUBSET:net,_=load(home/(SOLVER if name in ARMS else CTRL),slot,name,tick)
            for (p,g),(_,v,y,stats)in worlds.items():
                n=len(v)
                c=choice[p,g]
                score=None
                if name in SUBSET:
                    rows=torch.as_tensor(v.reshape(-1,77),device="cuda",dtype=torch.float32)
                    if name==PRIMARY:
                        mat=group_matrix(net,"cuda")
                        pred=torch.cat([extract(net,z,mat)for z in rows.split(512)])
                        if stats is not None:
                            score=pred[:,16+FIELD.index("p_improve")].cpu().numpy().reshape(CASES,4,2,N)
                        f=pred[:,:16].cpu().numpy().reshape(n,N,16)
                    else:
                        pred=torch.cat([net(z)for z in rows.split(512)])
                        f=pred.cpu().numpy().reshape(n,N,16)
                else:
                    path=directory/f"{p}_{g}.npz"
                    md=ar.get(path.with_suffix(".json"))
                    f=ar.load(path,md["sha"])["pred"][:,:,LINEAR.index(name)]
                assert np.isfinite(f).all()
                if stats is not None:
                    pair+=pair_record(p,g,tick,slot,name,y,f.reshape(CASES,4,2,N,16),c,stats,score)
                else:
                    history+=historical(p,g,tick,slot,name,y,f,c)
            if name in SUBSET:del net
            print("complete",slot,tick,name,flush=True)
    for name,arr in (("challenge",pair),("previous",history)):
        dest=folder/f"{name}{slot}.csv"
        table(dest,arr)
        ar.put(dest.with_suffix(".json"),dict(sha=ar.stamp(dest),count=len(arr),slot=slot))
    print("end",slot,flush=True)


if __name__=="__main__":
    path,slot,root,job=sys.argv[1:]
    fn=analytic if job=="analytic"else run
    fn(Path(root),Path(path),int(slot))
