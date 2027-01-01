"""Matched cluster contrasts, posterior diagnostics and archived external scores."""
from pathlib import Path
import numpy as np
import sys,csv
from . import score376 as s,thermal375 as t,heat372 as h
from .registry import ar,table
from .report69 import archive
ROOT="boot377a"
LOCK="b546cbb7f7765718fd3fbc18f98b0006a59f8c8e25a805fea4c52e19300b5fe0"
DRAWS=10000
ENDPOINTS=("field","mae","peak","max_abs")
def blocks(idx):
    for key,pick in [("all",np.ones(len(idx),bool))]+[(name,idx[:,1]==j)for j,name in enumerate(s.REGIMES)]+[
          (name,idx[:,4]==j)for j,name in enumerate(s.LAY)]+[("d"+str(j),idx[:,0]==j)for j in range(2)]+[
          ("s"+str(val),idx[:,3]==val)for val in np.unique(idx[:,3])]:
        sel=idx[pick]
        tags,inv=np.unique(sel[:,:3],axis=0,return_inverse=True)
        inv=inv.reshape(-1)
        n=len(tags)
        assert (np.bincount(inv)==len(inv)//n).all()
        rng=np.random.default_rng(177196)
        W=rng.multinomial(n,np.full(n,1./n),size=DRAWS).astype(float)/n
        M=(np.arange(n)[:,None]==inv).astype(float)
        M/=M.sum(1,keepdims=True)
        yield key,pick,M,W
def check(home):
    f=home/s.ROOT/"sealed.json"
    assert ar.stamp(f)==LOCK
    rec=ar.get(f)
    assert rec["predictions"]==s.LOCK
    for i in range(8):
        assert ar.get(f.parent/f"r{i}.json")["sha"]==rec["blocks"][i]
def paired(X,names,primary,idx,grid,external=False):
    ans=[]
    main=names.index(primary)
    others=[i for i in range(len(names))if i!=main]
    for grp,pick,M,W in blocks(idx):
        y=X[pick]
        z=(M@y.reshape(len(y),-1))
        draws=(W@z).reshape(len(W),*y.shape[1:])
        assert np.max(np.abs(z.mean(0).reshape(y.shape[1:])-y.mean(0)))<1.e-9
        for w,window in enumerate(s.WINDOWS):
            for k in range(y.shape[-1]):
                if k and (grid!=1 or grp!="all"):continue
                d=draws[:,w,:,k]
                sub=y[:,w,:,k]
                means=sub.mean(0)
                target=means[main]
                for j in others+[None]:
                    name=names[j]if j is not None else "best"
                    selected=j if j is not None else others[np.argmin(means[others])]
                    ref=means[selected]
                    orig=sub[:,selected]-sub[:,main]
                    delta=(d[:,j]if j is not None else d[:,others].min(1))-d[:,main]
                    lo,hi=np.quantile(delta,[.025,.975])
                    ans.append(dict(grid=grid,group=grp,n=len(sub),clusters=len(M),window=window,metric=ENDPOINTS[k],
                        control=name,selected=names[selected],estimate=target,reference=ref,delta=ref-target,
                        percent=100.*(ref-target)/ref,lo=lo,hi=hi,p_positive=(delta>0).mean(),
                        trial_wins=int((orig>0).sum()),trial_ties=int((orig==0).sum()),
                        block_wins=int(((M@orig)>0).sum())))
    return ans
def diagnostics(vals,idx,grid):
    rows=[]
    p=vals["qa"][:,0]
    e=vals["qa"][:,1:3]
    assert (p>=0).all()and(p<=1).all()and e.min()>=1.-1.e-8
    mass=np.stack([1.-p,p],1)
    mix=1./(mass**2/e).sum(1)
    z=vals["diag"]
    for grp,pick,M,W in blocks(idx):
        for m in range(2):
            prefix="Free"if m==0 else ""
            for j,name in enumerate(s.WINDOWS[:3]):
                a=vals["err"][pick,j,t.NAMES.index(prefix+"Mean"),0]
                b=vals["err"][pick,j,t.NAMES.index(prefix+"Median"),0]
                g=z[pick,j,m*2]
                spread=z[pick,j,m*2+1]
                delta=a-b
                cor=lambda a,b:float(np.corrcoef(a,b)[0,1])if np.std(a)*np.std(b)>1.e-15 else 0.
                ess=(e[:,1]if m==0 else mix)[pick]
                hard=ess<32
                easy=~hard
                rows.append(dict(grid=grid,group=grp,window=name,method=prefix+"Median",n=len(a),
                   ess_min=ess.min(),ess_median=np.median(ess),below32=int(hard.sum()),
                   reliable_loss=b[easy].mean()if easy.any()else "",unreliable_loss=b[hard].mean()if hard.any()else "",
                   expected=g.mean(),actual=delta.mean(),gain_corr=cor(g,delta),spread_corr=cor(spread,b),
                   anchor_deviation=np.abs(g-delta).mean(),mean_spread=spread.mean(),high=b[np.argsort(spread)[-len(b)//4:]].mean(),
                   low=b[np.argsort(spread)[:len(b)//4]].mean(),mean_squared=(a*a).mean(),median_squared=(b*b).mean()))
    return rows
def original(home,records):
    ext=s.csvread(h.checked(home,"data/evaluation_metrics.csv"))
    fits=s.csvread(h.checked(home,"data/fit_parameters.csv"))
    keys={(v["calibration_date"][:10],v["regime"],float(v["imposed_offset_K"]),float(v["noise_sigma_K"]),
          int(v["seed"]),v["layout"]):i for i,v in enumerate(records)}
    assert len(keys)==1200 and len(fits)==2400 and len(ext)==7200
    checks={r["fit_id"]:r for r in fits}
    assert len(checks)==2400 and all(r["success"]=="True"for r in fits)
    xx=np.full((1200,4,2,4),np.nan)
    names=["naive_kh","joint_khb"]
    for r in ext:
        k=(r["calibration_date"],r["regime"],float(r["bias_true_K"]),float(r["noise_sigma_K"]),
           int(r["seed"]),r["layout"])
        i=keys[k]
        assert checks[r["fit_id"]]["trial_id"]==r["trial_id"]
        j=("within_window","hot_july10","august15").index(r["scenario"])
        assert int(r["evaluation_hours"])==[24,96,96][j]and r["evaluation_date"]==[k[0],*h.DATES[2:]][j]
        b=names.index(r["method"])
        assert np.isnan(xx[i,j,b]).all()
        xx[i,j,b]=[float(r[k])for k in ["field_rmse_K","field_mae_K","grid_peak_rmse_K","field_max_abs_K"]]
    xx[:,3]=xx[:,1:3].mean(1)
    assert np.isfinite(xx).all()
    return xx,names
def audit(root,home,i):
    # Independent CPU scoring of every field in this shard, keyed by date, source and offset.
    check(home)
    entries=s.ledger(home)
    raw=s.trials(home)
    f=h.checked(home,"data/reference_fields.npz")
    forcing=s.csvread(h.checked(home,"data/historical_forcing.csv"))
    gt={};hist={}
    with np.load(f,allow_pickle=False)as bundle:
        for j,ref in enumerate(bundle["reference_id"]):
            day=bundle["window_start_utc"][j]
            a=[u for u in forcing if u["window_start_utc"][:10]==day]
            assert np.allclose(bundle["load_pu"][j],[float(v["load_pu"])for v in sorted(a,key=lambda r:int(r["hour"]))])
            key=(bundle["regime"][j],float(bundle["imposed_offset_K"][j]))
            gt[(*key,day)]=bundle["T_common"][j]
            hist[ref]=key
    assert len(hist)==len(gt)==60
    scores=s.stack(home/s.ROOT,i%4)["err"]
    checks=[]
    for line in entries:
        if int(line["slot"])!=i:continue
        p=home/t.ROOT/line["file"]
        assert ar.stamp(p)==line["sha"]
        with np.load(p,allow_pickle=False)as data:
            ids=data["index"]
            pred=data["pred"].reshape(len(ids),len(t.NAMES),216,216)
        worst=np.zeros(4)
        for n,ix in enumerate(ids):
            v=raw[ix]
            key=hist[v["reference_id"]]
            steps=0
            for j,d in enumerate([v["calibration_date"][:10],*h.DATES[2:]]):
                y=gt[(*key,d)][73 if j==0 else 1:]
                u=pred[n,:,steps:steps+len(y)]
                steps+=len(y)
                a=np.abs(u-y)
                b=u.max(-1)-y.max(-1)
                vals=np.column_stack([np.linalg.norm(a.reshape(len(a),-1),axis=1)/np.sqrt(y.size),
                     a.reshape(len(a),-1).mean(1),np.linalg.norm(b,axis=1)/np.sqrt(len(y)),a.reshape(len(a),-1).max(1)])
                worst=np.maximum(worst,np.max(np.abs(vals-scores[ix,j]),0))
            assert steps==216
        assert np.max(worst)<1.e-9
        checks.append(dict(slot=i,file=p.name,trials=len(ids),methods=len(t.NAMES),**dict(zip(ENDPOINTS,worst))))
        del pred
    assert len(checks)==4
    ar.put(root/f"r{i}.json",dict(checks=checks))
    print("end",i,flush=True)
def summary(root,home):
    check(home)
    raw=s.trials(home)
    idx=s.groups(raw)
    ext,names=original(home,raw)
    contrasts=[];diagnostics0=[]
    for j in range(4):
        values=s.stack(home/s.ROOT,j)
        contrasts+=paired(values["err"],t.NAMES,t.PRIMARY,idx,j)
        diagnostics0+=diagnostics(values,idx,j)
        if j==1:
            joint=np.concatenate([ext,values["err"][:,:,t.NAMES.index(t.PRIMARY):t.NAMES.index(t.PRIMARY)+1]],2)
            external=paired(joint,[*names,t.PRIMARY],t.PRIMARY,idx,1,True)
    audits=[v for i in range(8) for v in ar.get(root/f"r{i}.json")["checks"]]
    print("audit",max(r[k] for k in ENDPOINTS for r in audits))
    for r in contrasts+external:
        if r["grid"]!=1 or r["metric"]!="field":continue
        if (r["group"]in ("all","source_mismatch")and r["control"]=="best"and r["window"]!="within"and r in contrasts)or(
              r["group"]=="all"and r["window"]=="transfer"and r["control"]in ("Mean","Free","joint_khb","naive_kh")):
            print(r["group"],r["window"],r["selected"],*[round(r[k],6)for k in ("reference","delta","lo","hi","p_positive")])
    for r in diagnostics0:
        if r["grid"]==1 and r["group"]=="all"and r["method"]=="Median":
            print(r["window"],*[round(r[k],5)for k in ("ess_min","below32","expected","actual","gain_corr","spread_corr","low","high")])
    files={}
    for k,z in (("paired",contrasts),("external",external),("posterior",diagnostics0),("audit",audits)):
        f=root/f"{k}.csv"
        table(f,z)
        files[f.name]=ar.stamp(f)
    ar.put(root/"sealed.json",dict(scores=LOCK,draws=DRAWS,hashes=files))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack377_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:audit(root,home,int(job))
