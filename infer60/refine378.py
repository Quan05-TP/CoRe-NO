"""Post-score numerical convergence diagnostic. Does not choose the primary rule or the prior."""
from pathlib import Path
import sys,math
import numpy as np
import torch
from . import boot377 as b,score376 as s,thermal375 as t,heat372 as h
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
ROOT="refine378a"
COUNTS=(16384,16384)
SHIFT=(8739,19773)
def decisions(spec,cols):
    points,cands,w,free,stats,H,der,pt=spec
    B,R=cols
    n=len(points)
    z=cands@B
    start=tick()
    u=(w[:,None]@z).squeeze(1)
    mean=tick()-start
    start=tick()
    v,f,_,_=t.decide(z,w,R.shape[1])
    median=tick()-start
    assert (v-u).abs().max()<1.e-9
    base=points@B
    single,robust,_,_=t.decide(z[:,t.SAMPLES:],free,R.shape[1])
    return torch.cat([base,single[:,None],robust[:,None],u[:,None],f[:,None]],1)@R+20.,mean,median
def fit(root,home,i):
    b.check(home)
    start=tick()
    l=i%4;day=i//4
    A,outs,test=t.bank(home,1,day)
    ids=t.LAYOUTS[l]
    A,R,_=t.sensors(A,ids)
    raw=t.calibration(home,day)[ids]
    index=np.array([q[0]for q in raw])
    entry=next(q for q in s.ledger(home)if int(q["slot"])==day*4+1 and int(q["layout"])==l)
    f=home/t.ROOT/entry["file"]
    assert ar.stamp(f)==entry["sha"]
    with np.load(f,allow_pickle=False)as z:
        assert np.array_equal(z["index"],index)
        orig=h.gpu(z["pred"])
        q0=z["qa"]
    trials=s.trials(home)
    _,y,keys=s.targets(home)
    full=[]
    for j in index:
        v=trials[j]
        key=(v["regime"],float(v["imposed_offset_K"]))
        full.append(np.concatenate([y[keys[key+(h.DATES[day],)],73:],*[y[keys[key+(d,)],1:]for d in h.DATES[2:]]]))
    truth=h.gpu(np.stack(full))
    def score(y):return s.measure(y.reshape(len(raw),len(t.NAMES),216,216),truth).cpu().numpy()
    err=[score(orig)]
    ref=s.stack(home/s.ROOT,1)["err"][index]
    assert np.max(np.abs(err[0]-ref))<1.e-9
    stats=[q0];drift=[];perf=[]
    proposal=t.proposal
    for j,N in enumerate(COUNTS):
        t.SAMPLES=N
        t.proposal=lambda A,Y,sigma,mode,n,seed:proposal(A,Y,sigma,mode,n,seed+SHIFT[j])
        start1=tick();parts=[];qa=[];mean=0.;median=0.
        for base in range(0,len(raw),10):
            rows=raw[base:base+10]
            ix,sigma,x=zip(*rows)
            state=t.ways(A,h.gpu(np.stack(x))@R.T,h.gpu(sigma))
            qa.append(state[4].cpu().numpy())
            pred=[]
            for col in outs:
                r,u,v=decisions(state,col)
                pred.append(r)
                mean+=u;median+=v
            parts.append(torch.cat(pred,-1))
            del state
        arr=torch.cat(parts,0)
        z=(arr-orig).square().mean(-1).sqrt().cpu().numpy()
        assert np.max(z[:,:4])<1.e-5,np.max(z[:,:4])
        stats.append(np.concatenate(qa))
        drift.append(z)
        err.append(score(arr))
        perf.append(dict(slot=i,day=day,layout=s.LAY[l],draws=N,repeat=j,seconds=tick()-start1,
            mean_seconds=mean,median_seconds=median,n=len(index)))
        print(i,j,round(tick()-start,1),round(z[:,-1].max(),5),flush=True)
    p=root/f"unit{i}.npz"
    stamp=save(p,index=index,err=np.stack(err,1),qa=np.stack(stats,1),drift=np.stack(drift,1))
    ar.put(root/f"r{i}.json",dict(sha=stamp,perf=perf))
    print("end",i,round(tick()-start,2),flush=True)
def summary(root,home):
    groups=[];times=[]
    for i in range(8):
        r=ar.get(root/f"r{i}.json")
        times+=r["perf"]
        f=root/f"unit{i}.npz"
        assert ar.stamp(f)==r["sha"]
        with np.load(f,allow_pickle=False)as z:groups.append({k:z[k]for k in z.files})
    vals={k:np.concatenate([v[k]for v in groups],0)for k in groups[0]}
    ids=np.argsort(vals["index"])
    assert np.array_equal(vals["index"][ids],np.arange(1200))
    X,Q,D=[vals[k][ids]for k in ("err","qa","drift")]
    idx=s.groups(s.trials(home))
    mass=Q[:,:,0]
    ess=1./((1-mass)**2/Q[:,:,1]+mass**2/Q[:,:,2])
    rows=[];paired=[]
    for j in range(3):
        for sel,pick,_,_ in b.blocks(idx):
            drift=D[pick,j-1]if j else np.zeros_like(D[pick,0])
            for m,name in enumerate(t.NAMES):
                q=drift[:,m]
                loss=X[pick,j,3,m,0]
                rows.append(dict(repeat=j,group=sel,n=len(q),method=name,field=loss.mean(),
                     drift=q.mean(),p95=np.quantile(q,.95),maximum=q.max(),below32=int((ess[pick,j]<32).sum()),
                     ess_min=ess[pick,j].min(),mass=mass[pick,j].mean(),
                     mass_shift=np.mean(np.abs(mass[pick,j]-mass[pick,0]))))
        pair=b.paired(X[:,j],t.NAMES,t.PRIMARY,idx,1)
        for r in pair:
            if r["metric"]=="field":paired.append(dict(repeat=j,**r))
        print(j,[(r["method"],round(r["field"],6),round(r["drift"],6))for r in rows
              if r["group"]=="all"and r["repeat"]==j and r["method"]in ("Median","Mean","Pick","FreeMedian")])
        print("low ess",int((ess[:,j]<32).sum()),"mass shift",round(np.abs(mass[:,j]-mass[:,0]).mean(),6))
    names={}
    for name,r in (("times",times),("changes",rows),("paired",paired)):
        p=root/f"{name}.csv"
        table(p,r)
        names[p.name]=ar.stamp(p)
    ar.put(root/"sealed.json",dict(underlying=b.LOCK,files=names,counts=COUNTS,shift=SHIFT,
           hashes=[ar.get(root/f"r{i}.json")["sha"]for i in range(8)]))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*names,"sealed.json"],"pack378_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if job=="summary":summary(root,home)
    else:fit(root,home,int(job))
