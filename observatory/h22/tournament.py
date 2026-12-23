"""Score both checkpoints, three information designs and one preregistered nominee.

All arithmetic after prediction is float64. Keep a replay by cluster,
never export query observations, absolute identifiers, or response maps.
"""
import csv,json,sys
from pathlib import Path
import numpy as np
from . import outcomes as P,paired_risk as R,compare as B,select as D,lock,run as U
from ..h21 import policy,exterior as E

BASE=("Hold","Trace","TraceJ0","BoundedAKR","FullAKR","Flow.Free",
      "Flow.Joint","Dispatch.NoLaw","Opening.Kinetic","Passage.Fixed",
      "Arrival.Fixed","Full-pace-coherent","Aligned.Joint","DeepONet","SHRED","FNO","UNet")
ROUTES=("pilot",*B.MODES)
CHECKS=("timed","early")
PANELS=P.ALL

def roster(nominee):
    if nominee not in D.CANDIDATES:raise ValueError("eligibility")
    names=(nominee,)+tuple(k for k in B.M.CLOSED+B.NEURAL if k!=nominee)
    if len(set(names))!=len(names)or len(names)!=len(B.NEURAL)+len(B.M.CLOSED):raise ValueError("roster")
    return names

def table(path,rows):
    if not rows:raise ValueError(path)
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def route(z,choice):
    # z axes [layout, origin, ...]
    if z.shape[:2]!=(2,len(choice)) or np.any((choice<0)|(choice>1)):
        raise ValueError("choice")
    return z[choice,np.arange(len(choice))]

def stack(z,choice):
    return np.stack((route(z,choice),z[0],z[1]))

def controls(root):
    data={}
    timing=[]
    for m in B.MODES:
        for k in B.M.ANALYTIC:
            path=root/"analytic"/(m+"_"+k+".npz")
            r=json.loads(path.with_suffix(".json").read_bytes())
            with np.load(path)as d:
                readers=[name for name in d.files if name in B.M.CLOSED]
                for name in readers:data[m,name]=d[name].astype(float)
                timing.append(dict(layout=m,arm=k,readers=len(readers),seconds=r["elapsed"],
                                   above=int(r["elapsed"]>B.CAP)))
    return data,timing

def unit(root,analytic,arm,mode,seed):
    if arm in B.M.CLOSED:
        a=analytic[mode,arm]
        return a,a,None
    path=root/"trial"/(D.name(seed,mode,arm)+".npz")
    with np.load(path)as d:
        p=d["pred"].astype(float)
        q=d["early"].astype(float)
    rec=json.loads(path.with_suffix(".json").read_bytes())
    checks=rec["checks"]
    last=max(c[1]for c in checks)
    step=lambda s:next(c[1]for c in checks if c[0]==s)
    row=dict(arm=arm,layout=mode,seed=seed,steps=rec["steps"],chosen=rec["chosen"],
             selection_s=step(rec["chosen"]),fixed_s=step(B.FIXED),last_s=last,
             funding_s=rec["funding"],forecast_s=rec["inference"],
             calibration_s=rec["calibration"],aux_s=rec["auxiliary"],peak_bytes=rec["peak"])
    return p,q,row

def gather(root,names,choice,y,groups):
    # Use the same reduction ordering for the vectorized loss and the
    # stand-alone zero predictor, even for column-indexed NumPy views.
    y=np.ascontiguousarray(y,dtype=np.float64)
    classic,analytic=controls(root)
    shape=(len(CHECKS),len(ROUTES),len(names),len(B.SEEDS))
    loss=np.empty((*shape,len(y)))
    times=[]
    for i,arm in enumerate(names):
        for j,seed in enumerate(B.SEEDS):
            read=[unit(root,classic,arm,m,seed)for m in B.MODES]
            times.extend(row for a,b,row in read if row is not None)
            for b in range(len(CHECKS)):
                z=stack(np.stack([r[b]for r in read]),choice)
                loss[b,:,i,j]=R.rms(z-y)
    if not np.isfinite(loss).all():raise ValueError("risk")
    ref=R.rms(y)
    np.testing.assert_array_equal(loss[:,:,names.index("Hold")],
                                  np.broadcast_to(ref,loss[:,:,names.index("Hold")].shape))
    return loss,times,analytic

def compress(loss,groups):
    out={k:loss[...,q].mean(-1)for k,q in groups.items()}
    return out

def contest(costs,names,checkpoint,route_idx,reps=10000):
    # Pre-averaged cluster means retain a singleton within-cluster axis.
    mult=route_idx is None
    titles=list(names)
    if mult:
        titles+=[m+"::"+arm for m in B.MODES for arm in names]
    blocks=[]
    g={}
    n=0
    for k in P.MAIN:
        u=costs[k][checkpoint]
        v=u.reshape(-1,*u.shape[2:]) if mult else u[route_idx]
        blocks.append(v)
        w=v.shape[-1]
        g[k]=np.arange(n,n+w)[:,None]
        n+=w
    return R.compare(np.concatenate(blocks,-1),titles,g,BASE,reps=reps)

def report(costs,names,target,reps=10000):
    main={}
    rows=[]
    risks=[]
    for b,check in enumerate(CHECKS):
        for i,label in enumerate((*ROUTES,"expanded")):
            res=contest(costs,names,b,None if label=="expanded"else i,reps)
            s=res["stats"]
            main[check+"_"+label]=s
            for k in P.MAIN+("macro",):
                t=s[k]
                rows.append(dict(budget=check,design=label,panel=k,readers=len(res["titles"]),
                      rank=t.get("rank",""),wins=t.get("wins",""),pass_rule=int(t["stable"]),
                      rival=t.get("rival",""),risk=t.get("own",""),min_other=t.get("risk",""),
                      gain_pct=t["estimate"],fixed_low=t["fixed"][0],fixed_high=t["fixed"][1],
                      joint_low=t["joint"][0],joint_high=t["joint"][1],
                      **{u:t.get("restricted",{}).get(u,"")for u in BASE}))
            if label=="expanded":continue
            for k in PANELS:
                z=costs[k][b,i].mean(-1)
                means=z.mean(-1)
                for l,arm in enumerate(names):
                    risks.append(dict(budget=check,design=label,panel=k,arm=arm,
                           rank=int(1+(means<means[l]).sum()),risk=means[l],
                           hold_pct=R.gain(means[l],means[names.index("Hold")]),
                           vs_Trace_pct=R.gain(means[l],means[names.index("Trace")]),
                           sd_seed=z[l].std(ddof=1)))
    D.dump(target/"inference.json",main)
    table(target/"main.csv",rows)
    table(target/"risk.csv",risks)
    return main

def acquisition(loss,groups,names,choice,g):
    # The maximum of per-reading potential outcomes is unattainable.
    # Supply it as a diagnostic only. Include the best static design.
    def corr(a,b):
        a=a-a.mean()
        b=b-b.mean()
        den=np.linalg.norm(a)*np.linalg.norm(b)
        return float(np.dot(a,b)/den)if den>0 else ""
    rows=[]
    for k,q in groups.items():
        idx=q.ravel()
        for b,check in enumerate(CHECKS):
            z=loss[b].mean(-2)[...,idx]
            picked,long,short=z
            np.testing.assert_array_equal(np.where(choice[idx],short,long),picked)
            for j,arm in enumerate(names):
                v=short[j]
                u=long[j]
                d=u-v
                s=g[idx]
                h=choice[idx]
                p=picked[j]
                fixed=min(u.mean(),v.mean())
                # Random policy matched to this pilot policy's action frequency.
                rand=v.mean()*h.mean()+u.mean()*(1.-h.mean())
                rows.append(dict(panel=k,budget=check,arm=arm,short_frac=h.mean(),
                   corr=corr(s,d),accuracy=np.mean(np.where(d==0,.5,h==(d>0))),
                   long_risk=u.mean(),short_risk=v.mean(),chosen_risk=p.mean(),
                   oracle_risk=np.minimum(u,v).mean(),
                   gain_static_pct=R.gain(p.mean(),fixed),gain_random_pct=R.gain(p.mean(),rand)))
    return rows

def replay(path,reps=10000):
    receipt=json.loads((path/"design.json").read_bytes())
    if receipt["sha"]!=E.digest(path/"cluster.npz"):raise ValueError("replay")
    with np.load(path/"cluster.npz",allow_pickle=False)as d:
        names=tuple(d["names"].tolist())
        if names!=roster(names[0])or list(d["seeds"])!=list(B.SEEDS):raise ValueError("readers")
        costs={k:d[k]for k in PANELS}
    read=json.loads((path/"inference.json").read_bytes())
    for b,check in enumerate(CHECKS):
        for i,label in enumerate((*ROUTES,"expanded")):
            x=contest(costs,names,b,None if label=="expanded"else i,reps)["stats"]
            y=read[check+"_"+label]
            for k in (*P.MAIN,"macro"):
                for j in ("estimate","fixed","joint","stable"):
                    np.testing.assert_allclose(x[k][j],y[k][j],rtol=1.e-10,atol=1.e-9)
                if k!="macro"and(x[k]["rival"],x[k]["rank"],x[k]["wins"])!=(
                       y[k]["rival"],y[k]["rank"],y[k]["wins"]):raise ValueError("ordering")
    print("paired inference reproduced",reps,flush=True)

def evidence(root,pin,out,work):
    src=work
    X,Y,groups=P.load(root,pin,root.parent/"sealed",root.parent/"blind")
    cert=json.loads((root/"seal.json").read_bytes())
    nominee=cert["primary"]
    U.supply.check(src,root.parent/"pack",cert["stock"])
    if cert["n"]!=len(Y)or cert["seeds"]!=list(B.SEEDS):raise ValueError("trial sizes")
    names=roster(nominee)
    with np.load(root/"policy.npz",allow_pickle=False)as data:
        choice=data["choice"]
        g=data["gain"]
        h,val,_,idx=policy.acquire(policy.fit(src),X)
        np.testing.assert_array_equal(data["receipt"],idx)
        np.testing.assert_array_equal(h,choice)
        np.testing.assert_allclose(g,val,atol=1.e-9,rtol=1.e-9)
    if Y.shape!=(len(X),500)or not np.isfinite(Y).all():raise ValueError("labels")
    return X,Y.astype("f8"),groups,choice,g,names

def score(root,pin,out,work):
    X,Y,groups,choice,g,names=evidence(root,pin,out,work)
    out.mkdir(parents=True,exist_ok=True)
    loss,times,analytic=gather(root,names,choice,Y[:,P.CENTER],groups)
    costs=compress(loss,groups)
    table(out/"runtime.csv",times)
    table(out/"closed.csv",analytic)
    table(out/"acquire.csv",acquisition(loss,groups,names,choice,g))
    del loss
    path=out/"cluster.npz"
    if path.exists():raise FileExistsError(path)
    np.savez_compressed(path,**costs,names=names,routes=ROUTES,checkpoints=CHECKS,
                        seeds=B.SEEDS,hash=pin)
    D.dump(out/"design.json",dict(hash=pin,nominee=names[0],sha=E.digest(path),
           panels={k:list(a.shape)for k,a in groups.items()},axes=["budget","design","reader",
           "seed","cluster"],budgets=CHECKS,designs=ROUTES,readers=names,seeds=B.SEEDS))
    main=report(costs,names,out)
    for k,v in main.items():
        print(k,[round(v[q]["estimate"],5)for q in (*P.MAIN,"macro")],v["passes"],flush=True)
    print("broad win",all(main[b+"_"+j]["passes"]for b in CHECKS for j in ("pilot","expanded")))

if __name__=="__main__":
    if sys.argv[1]=="replay":replay(Path(sys.argv[2]))
    else:score(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
