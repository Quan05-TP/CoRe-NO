"""Lock all H7 predictions before scoring. Only this stage reads test responses."""
import json
from pathlib import Path
import sys
import numpy as np
from evolve import panel
from latent import diagnostics
from candidate import stats
from candidate.score import table
from . import predict,extra

SLOTS=tuple(range(8))
DEPLOYED=predict.DEPLOYED+extra.DEPLOYED
ALL=predict.ALL+extra.ALL
PFX=("Mixed","Real","Local")
PRIMARY=tuple(p+"Scope" for p in PFX)
CANDIDATES=PRIMARY+predict.physical.ARMS
LEVELS=("field","change")


def receipt(base,t,slot,folder):
    path=base/folder/f"{t}.{slot}.npz"
    obj=json.loads(path.with_suffix(".json").read_bytes())
    driver=predict if folder=="pred" else extra
    if (obj["task"]!=t or obj["slot"]!=slot or obj["sha"]!=panel.sha(path) or
        obj["fold"]!=(t if t!="Shear" else "RB") or
        obj["program"]!=panel.sha(driver.__file__) or
        obj["pin"]!=panel.sha(base/"queries"/(t+".test.npz"))):
        raise ValueError(path)
    return path,obj


def seal(base):
    entries={}
    for t in predict.TASKS:
        for side,slots in (("pred",SLOTS+("cpu",)),("plus",SLOTS)):
            for s in slots:
                p,obj=receipt(base,t,s,side)
                entries[side+"/"+p.name]=[obj["sha"],panel.sha(p.with_suffix(".json"))]
    for d,n in (("mixed",288),("real",288),("local",144)):
        if len(list((base/d).glob("*.json")))!=n:
            raise ValueError(d)
    path=base/"seal.json"
    if not path.exists():
        with path.open("x") as f:
            json.dump(entries,f,indent=2,sort_keys=True)
    if json.loads(path.read_bytes())!=entries:
        raise ValueError("invalid seal")
    return panel.sha(path)


def load(base,t):
    rows={}
    records=[]
    for side in ("pred","plus"):
        for s in SLOTS:
            f,m=receipt(base,t,s,side)
            with np.load(f,allow_pickle=False) as z:
                for k in z.files:
                    rows.setdefault(k,[]).append(z[k])
            if t in panel.TASKS:
                records.extend(dict(task=t,name=k,**v) for k,v in m["weights"].items())
    data={k:np.stack(v) for k,v in rows.items()}
    with np.load(receipt(base,t,"cpu","pred")[0],allow_pickle=False) as z:
        for k in z.files:
            data[k]=np.broadcast_to(z[k],(8,)+z[k].shape)
    if set(data)!=set(ALL) or any(a.shape!=(8,64,2,100) or not np.isfinite(a).all() for a in data.values()):
        raise ValueError("prediction inventory")
    return data,records


def controls(a):
    exclude=lambda items:[b for b in items if a!=b]
    sets=dict(Trace=["Trace"],history=list(predict.HISTORY),full=exclude(DEPLOYED),
              original=exclude(predict.DEPLOYED))
    if a in PRIMARY:
        p=a[:-5]
        sets["prior"]=["SpectralProbe" if p=="Local" else "Physics"]
        sets["matched"]=[b for b in DEPLOYED if b.startswith(p+"Ref")]
        sets["within_group"]=exclude([b for b in DEPLOYED if b.startswith(p)])
        for b in ("Blind","Scalar","Shuffle","TimeOnly","SpaceOnly","Free"):
            if p+b in DEPLOYED:
                sets["trained_"+b]=[p+b]
        for b in extra.EDIT:
            sets["fixed_"+b]=[p+"Test"+b]
    return sets


def errors(pred,y):
    change=y[:,1]-y[:,0]
    est=pred[:,:,1]-pred[:,:,0]
    diffs=(pred-y,est-change)
    rmse=[np.mean(u.reshape(8,64,-1)**2,axis=2)**.5 for u in diffs]
    depth=np.minimum.reduce(np.indices((10,10)).tolist()+(9-np.indices((10,10))).tolist()).ravel()
    row={}
    for name,u,r in zip(LEVELS,diffs,rmse):
        row[name]=r.mean()
        for region,mask in (("edge",depth<2),("core",depth>=2),("center",depth>=3)):
            residual=u[...,mask].reshape(8,64,-1)
            row[name+"_"+region]=np.sqrt(np.mean(residual**2,2)).mean()
    row.update(diagnostics._pooled(est,change))
    return rmse,row


def raw(base,t):
    path=base/"labels"/(t+".test.npz")
    info=json.loads(path.with_name(t+".source.json").read_bytes())["splits"]["test"]
    if info["sha256"]!=panel.sha(path):
        raise ValueError("label pin")
    with np.load(path) as z,np.load(base/"queries"/path.name) as q:
        if not np.array_equal(z["x"][:,:,panel.MASK],q["readings"]):
            raise ValueError("misaligned readings")
        labels=z["group"].tolist()
        truth=z["y"].astype(float)
    if (len(set(labels))!=64 or set(labels)!=set(info["ranges"]) or truth.shape!=(64,2,100)
            or not np.isfinite(truth).all()):
        raise ValueError("label inventory")
    return labels,truth,info["ranges"]


def score(base,folder,pin):
    if seal(base)!=pin:
        raise ValueError("wrong pin")
    folder.mkdir(exist_ok=False,parents=True)
    summary,contrasts,ids,ledger,detail=[],[],[],[],[]
    for t in predict.TASKS:
        forecasts,rows=load(base,t)
        ledger.extend(rows)
        groups,y,raw_ids=raw(base,t)
        ids.extend(dict(task=t,group=k,raw_sha256=raw_ids[k]) for k in groups)
        values={k:{} for k in LEVELS}
        for a in ALL:
            r,e=errors(forecasts[a],y)
            summary.append(dict(task=t,arm=a,**e))
            for k,v in zip(LEVELS,r):
                values[k][a]=v
            if a in PRIMARY+("Trace","Physics","SpectralProbe"):
                for i,g in enumerate(groups):
                    detail.append(dict(task=t,group=g,arm=a,field=r[0][:,i].mean(),change=r[1][:,i].mean()))
        for metric,vals in values.items():
            for a in CANDIDATES:
                for label,refs in controls(a).items():
                    stat=stats.compare(t,groups,vals,a,refs)
                    # Differences under 0.0001 percent are numerical ties.
                    effective=stat["stable"] and stat["gain_pct"]>1.e-4
                    contrasts.append(dict(task=t,metric=metric,primary=a,comparison=label,
                         strict=effective and stat["adjusted_lower"]>0,**stat))
            for a in PRIMARY:
                for ref in ("Trace",controls(a)["prior"][0]):
                    stat=stats.compare(t,groups,vals,a+"Updated",[ref])
                    contrasts.append(dict(task=t,metric=metric,primary=a+"Updated",comparison=ref,
                          strict=stat["stable"] and stat["gain_pct"]>1.e-4 and stat["adjusted_lower"]>0,**stat))
        print(t,len(groups),len(forecasts),flush=True)
    if len(set(r["raw_sha256"] for r in ids))!=256 or len(ledger)!=1920:
        raise ValueError("archive mismatch")
    for k,rows in dict(errors=summary,contrasts=contrasts,ids=ids,compute=ledger,
                       trajectories=detail).items():
        table(folder/(k+".csv"),rows)
    audit=dict(pin=pin,trajectories=len(ids),arms=ALL,deployable=DEPLOYED,receipts=len(ledger),
        code={p.name:panel.sha(p) for p in Path(__file__).parent.glob("*.py")},
        stats=panel.sha(stats.__file__),
        files={p.name:panel.sha(p) for p in folder.glob("*.csv")})
    (folder/"audit.json").write_text(json.dumps(audit,sort_keys=True,indent=2)+"\n")
    print("complete",pin,flush=True)


if __name__=="__main__":
    if len(sys.argv)==2:
        print(seal(Path(sys.argv[1])))
    else:
        score(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
