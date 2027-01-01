"""Freeze held-medium predictions, blind at both source fitting and inference."""
from pathlib import Path
import sys,csv,time
import torch
import numpy as np
from . import transfer358 as a
from . import migration357 as b
from .linear348 import load,resize,right,reduce,expand,filt,warm,spec
from .project349 import frame,View
from .registry import ar,save,table
from .mesh303 import tick
from .report69 import archive
ROOT="unknown359a"
LOCK="1e322dfdf9dddd08a9703abe61ac1a5c9e5b380a0f00610e807a44660e3ec576"
RATES=(1e-5,1e-4,1e-3,1e-2,.1,1.)
CLASSIC=("SourceRidge","SourceMin","SourceMean","Library","DualRidge","PairRidge","Zero")
def join(raw,arr):
    values=[b.prepare(v,arr)for v in raw.split(16)]
    return {k:torch.cat([x[k]for x in values]).half()for k in a.KEYS}
def load_model(home,row):
    path=home/a.ROOT/row["name"]
    assert ar.stamp(path)==row["weights"]
    model=a.Field(row["method"]).cuda()
    with np.load(path,allow_pickle=False)as z:
        model.load_state_dict({k:torch.from_numpy(z[k]).cuda()for k in z.files})
    return model.eval()
def budget(home):
    f=home/a.ROOT/"sealed.json"
    assert ar.stamp(f)==LOCK
    g=f.parent/"budget.csv"
    assert ar.stamp(g)==ar.get(f)["ledger"]
    with g.open()as h:rows=list(csv.DictReader(h))
    assert len(rows)==480
    return rows

def solve(P,x,R,r):
    B,Q,l=P
    u=(x@B.T@Q*filt(l,r))@Q.T
    p=expand(u,R).clamp(0.,1.)
    res=(u@B-x).norm(dim=1)/x.norm(dim=1).clamp_min(1e-8)
    return p,res

def regress(source,truth,query,lam):
    # Kernel ridge with relative damping. All matrices are in pressure-history space.
    l,Q=spec(source@source.T)
    H=query@source.T@Q
    if isinstance(lam,tuple):
        return [((H*filt(l,r))@Q.T@truth).clamp(0,1)for r in lam]
    return ((H*filt(l,lam))@Q.T@truth).clamp(0,1)

def references(home,held,x):
    start=tick()
    seen=a.source_pair(held)
    P=[frame(home,m)for m in seen]
    R=right(resize())
    tr=[load(home,m,"train","x").double()for m in seen]
    t=[load(home,m,"train","y").double()for m in seen]
    assert torch.equal(t[0],t[1])
    dv=[load(home,m,"dev","x").double()for m in seen]
    y=load(home,seen[0],"dev","y").double()
    assert torch.equal(y,load(home,seen[1],"dev","y").double())
    start_setup=tick()
    risk=[]
    for source in range(2):
        risk.append([a.metrics(solve(P[source],dv[1-source],R,r)[0],y)[0]for r in RATES])
    rate=RATES[int(np.argmin(np.mean(risk,axis=0)))]
    # A pooled training domain is also available to the linear estimators.
    mix=sum(z[0]for z in P)*.5
    l,Q=spec(mix@mix.T)
    direct=[]
    for i in range(2):
        options=regress(tr[i],t[i],dv[1-i],RATES)
        direct.append([a.metrics(v,y)[0]for v in options])
    rr=RATES[int(np.argmin(np.mean(direct,axis=0)))]
    setup=tick()
    x=x.double()
    out=[solve(k,x,R,rate)for k in P]
    best=torch.stack([s for _,s in out],1).argmin(1)
    preds=torch.stack([p for p,_ in out],1)
    cho=preds[torch.arange(len(x),device=x.device),best]
    avg=preds.mean(1)
    pred=solve((mix,Q,l),x,R,rate)[0]
    # A matched-pool library, plus direct regressions with and without pooling.
    tr_all=torch.cat(tr)
    train=torch.nn.functional.normalize(tr_all,dim=1)
    score=torch.nn.functional.normalize(x,dim=1)@train.T
    nbr=t[0][score.argmax(1)%len(t[0])]
    rdg=(regress(tr[0],t[0],x,rr)+regress(tr[1],t[1],x,rr))*.5
    # Solve the joint ridge in a 16384-by-16384 primal using a positive diagonal.
    # Scale by the dominant eigenvalue estimated by symmetric power iteration.
    G=tr_all.T@tr_all
    q=G.mean(1)
    for _ in range(40):q=torch.nn.functional.normalize(G@q,dim=0)
    top=q@(G@q)
    G.diagonal().add_(rr*top)
    joint=torch.cholesky_solve(x.T,torch.linalg.cholesky(G)).T
    rpool=joint@tr_all.T@torch.cat(t)
    fields=torch.stack([pred,cho,avg,nbr,rdg,rpool.clamp(0,1),torch.zeros_like(pred)])
    return fields.float(),dict(rate=rate,damping=rr,selection=setup-start_setup,load=start_setup-start,
                        time=tick()-setup,ratio_first=(best==0).float().mean().item())

@torch.no_grad()
def work(root,home,i):
    a.settings()
    t=warm()
    jobs=budget(home)
    rows=[]
    for h in range(3):
        path=root/f"receipt_{i}_{h}.json"
        if path.exists():
            old=ar.get(path)
            assert old["fit"]==LOCK and len(old["rows"])==len(a.NAMES)*2
            assert all(ar.stamp(root/r["file"])==r["sha"]for r in old["rows"])
            rows+=old["rows"]
            continue
        f=[v for v in jobs if int(v["held"])==h and int(v["slot"])==i]
        assert len(f)==2*len(a.NAMES)
        arr=b.table_for(home,h)
        x=torch.cat([load(home,h,k,"x")for k in ("test","digit")])
        if i==h:
            pred,stats=references(home,h,x)
            assert pred.isfinite().all()
            sha=save(root/f"fixed{h}.npz",pred=pred.cpu().numpy())
            ar.put(root/f"cost{h}.json",dict(stats,sha=sha,path=f"fixed{h}.npz"))
            del pred
        dev=a.inputs(home,h,"dev")
        t0=tick()
        inputs=join(x,arr)
        prep=tick()-t0
        one=join(x[:1],arr)
        sub=[]
        for r in f:
            net=load_model(home,r)
            pd=a.infer(net,dev)
            v=[a.metrics(q,y)[0]for q,y in zip(pd.chunk(2),dev["truth"].chunk(2))]
            diff=abs(float(np.mean(v))-float(r["mean"]))
            assert diff<1.e-5,(i,h,r["method"],diff)
            t0=tick()
            z=a.infer(net,inputs)
            secs=tick()-t0
            assert z.isfinite().all()and z.shape==(550,16384)
            drift=(a.infer(net,one)-z[:1]).norm().item()/max(1.e-8,z[:1].norm().item())
            assert drift<.02,(i,h,r["method"],drift)
            f0=f"p{i}_{h}_{r['method']}_{r['axis']}.npz"
            sha=save(root/f0,pred=z.cpu().numpy())
            sub.append(dict(m=h,slot=i,seed=a.SEEDS[i],axis=r["axis"],kind=r["method"],
                            weights=r["weights"],file=f0,sha=sha,seconds=secs,bank=prep,drift=drift,delta=diff))
        ar.put(path,dict(fit=LOCK,rows=sub))
        rows+=sub
        print("made",i,h,round(tick()-t,2),flush=True)
    print("end",i,tick()-t,flush=True)
def summary(root,home):
    rows=[r for i in range(8)for m in range(3)for r in ar.get(root/f"receipt_{i}_{m}.json")["rows"]]
    assert len(rows)==len({r["file"]for r in rows})==480
    assert all(ar.stamp(root/q["file"])==q["sha"]for q in rows)
    fixed=[ar.get(root/f"cost{m}.json")for m in range(3)]
    assert all(ar.stamp(root/q["path"])==q["sha"]for q in fixed)
    table(root/"predictions.csv",rows)
    ar.put(root/"sealed.json",dict(fit=LOCK,ledger=ar.stamp(root/"predictions.csv"),fixed=fixed,names=CLASSIC))
    print("locked",ar.stamp(root/"sealed.json"))
    print("validation max",max(q["delta"]for q in rows),"batch",max(q["drift"]for q in rows))
    archive(home,root,["predictions.csv","sealed.json"],"pack359_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:work(root,home,int(job))
