"""H9 test reporting in physical units. This step alone reads raw responses."""
from pathlib import Path
import json
import sys
import numpy as np
from candidate import stats
from candidate.score import table
from latent import diagnostics
from evolve import panel
from . import infer

SEEDS=tuple(range(8))
CANDIDATES=infer.PRIMARY+infer.drift.ARMS
METRICS=("change_center","field_center","field","change")
DEPTH=np.minimum.reduce([*np.indices((10,10)),*(9-np.indices((10,10)))]).ravel()


def receipt(b,t,s):
    path=b/"pred"/f"{t}.{s}.npz"
    r=json.loads(path.with_suffix(".json").read_bytes())
    if (r["task"]!=t or r["fold"]!=infer.fold_for(t) or r["slot"]!=s
            or r["program"]!=panel.sha(infer.__file__) or r["geometry"]!=panel.sha(infer.drift.__file__)
            or r["sha"]!=panel.sha(path) or r["pin"]!=infer.WINDOWS[t]["public_sha"]
            or panel.sha(b/"queries"/(t+".test.npz"))!=r["pin"]):
        raise ValueError(path)
    return path,r


def seal(b):
    pins={}
    for t in infer.TASKS:
        for s in SEEDS+("cpu",):
            path,r=receipt(b,t,s)
            pins[path.name]=[r["sha"],panel.sha(path.with_suffix(".json"))]
    for g,n in (("spectral",312),("relay",240),("source",192)):
        if len(list((b/g).glob("*.json")))!=n:
            raise ValueError(g)
    dest=b/"seal.json"
    if not dest.exists():
        with dest.open("x") as f:
            json.dump(pins,f,sort_keys=True,indent=2)
    if json.loads(dest.read_bytes())!=pins:
        raise ValueError("changed predictions")
    return panel.sha(dest)


def read(b,t):
    rows,ledger={},[]
    for s in SEEDS+("cpu",):
        path,m=receipt(b,t,s)
        with np.load(path,allow_pickle=False) as z:
            expected=set(infer.CPU) if s=="cpu" else set(infer.ALL)-set(infer.CPU)
            if set(z.files)!=expected:
                raise ValueError("inventory")
            for name in z.files:
                rows.setdefault(name,[]).append(z[name])
        if t in panel.TASKS:
            ledger.extend(dict(task=t,name=name,**r) for name,r in m["weights"].items())
    values={k:np.broadcast_to(np.stack(v),(8,64,2,100)) for k,v in rows.items()}
    if not all(np.isfinite(x).all() for x in values.values()):
        raise ValueError("corrupt output")
    return values,ledger


def truth(b,t):
    f=b/"labels"/(t+".test.npz")
    src=f.with_name(t+".source.json")
    if panel.sha(f)!=infer.WINDOWS[t]["raw_sha"] or panel.sha(src)!=infer.WINDOWS[t]["source_sha"]:
        raise ValueError(t)
    m=json.loads(src.read_bytes())["splits"]["test"]
    with np.load(f) as data,np.load(b/"queries"/f.name) as q:
        if not np.array_equal(data["x"][:,:,panel.MASK],q["readings"]):
            raise ValueError("mismatched labels")
        y=data["y"].astype(float)
        ids=data["group"].tolist()
    if y.shape!=(64,2,100) or not np.isfinite(y).all() or len(set(ids))!=64 or set(ids)!=set(m["ranges"]):
        raise ValueError("test data")
    return ids,y,m["ranges"]


def errors(pred,y):
    d=pred[:,:,1]-pred[:,:,0]
    target=y[:,1]-y[:,0]
    data={}
    for name,x in (("field",pred-y),("change",d-target)):
        for region,mask in (("",DEPTH>=0),("_edge",DEPTH<2),("_core",DEPTH>=2),("_center",DEPTH>=3)):
            data[name+region]=np.sqrt((x[...,mask].reshape(8,64,-1)**2).mean(2))
    row={k:v.mean() for k,v in data.items()}
    for kind,mask in (("center_",DEPTH>=3),("full_",DEPTH>=0)):
        row.update({kind+k:v for k,v in diagnostics._pooled(d[...,mask],target[:,mask]).items()})
    return data,row


def controls(a):
    pools=dict(Trace=["Trace"],hold=["Hold"],history=list(infer.HISTORY),
               full=[k for k in infer.DEPLOYED if k!=a])
    if a in infer.PRIMARY:
        p=a[:-4]
        available=infer.GROUPS[p][1].ARMS
        pools["prior"]=["SpectralProbe"]
        pools["matched"]=[p+k for k in available if k.startswith("Ref")]
        pools["group"]=[p+k for k in available if k!="Flow"]
        for k in available:
            if k!="Flow" and not k.startswith("Ref"):
                pools["trained_"+k]=[p+k]
        for k in infer.GROUPS[p][1].CHECKS:
            pools["fixed_"+k]=[p+"Fix"+k]
    return pools


def compare(task,ids,errors,a,refs):
    # File chunks in Maze are storage units. Like Acoustic, use trajectory resampling.
    r=stats.compare("Acoustic" if task=="Maze" else task,ids,errors,a,refs)
    r["stable"]=r["stable"] and r["gain_pct"]>1.e-4
    return r


def score(base,out,pin):
    if seal(base)!=pin:
        raise ValueError("invalid seal")
    out.mkdir(exist_ok=False)
    errors_out,contrasts,ids,ledger,detail=[],[],[],[],[]
    probe=[]
    for t in infer.TASKS:
        predictions,fit=read(base,t)
        ledger.extend(fit)
        groups,y,hashes=truth(base,t)
        ids.extend(dict(task=t,group=g,raw_sha256=hashes[g]) for g in groups)
        for s in SEEDS:
            forecasts=receipt(base,t,s)[1]["exterior"]
            if set(forecasts)!=set(infer.PRIMARY):
                raise ValueError("missing exterior audit")
            for a,mat in forecasts.items():
                if np.shape(mat)!=(64,4) or not np.isfinite(mat).all():
                    raise ValueError("malformed exterior audit")
                for g,(sq,energy,confidence,ratio) in zip(groups,mat):
                    probe.append(dict(task=t,group=g,arm=a,seed=s,sq=sq,energy=energy,
                                      confidence=confidence,relative_mse=ratio))
        values={m:{} for m in METRICS}
        for a in infer.ALL:
            data,row=errors(predictions[a],y)
            errors_out.append(dict(task=t,arm=a,**row))
            for m in METRICS:
                values[m][a]=data[m]
            if a in CANDIDATES+("Trace","Hold","SpectralProbe"):
                detail.extend(dict(task=t,group=g,arm=a,**{m:v[:,j].mean() for m,v in data.items()})
                              for j,g in enumerate(groups))
        for m,vals in values.items():
            for a in CANDIDATES:
                for key,refs in controls(a).items():
                    if m!="change_center" and key.startswith(("trained_","fixed_")):
                        continue
                    contrasts.append(dict(task=t,metric=m,primary=a,comparison=key,
                                          **compare(t,groups,vals,a,refs)))
            for a in infer.PRIMARY:
                contrasts.append(dict(task=t,metric=m,primary=a+"Updated",comparison="prior",
                                      **compare(t,groups,vals,a+"Updated",controls(a)["prior"])))
        print(t,len(predictions),len(groups),flush=True)
    if len(ledger)!=3360 or len(set(r["raw_sha256"] for r in ids))!=256:
        raise ValueError("test inventory")
    for name,items in dict(probe=probe,ids=ids,compute=ledger,trajectories=detail,errors=errors_out,contrasts=contrasts).items():
        table(out/(name+".csv"),items)
    meta=dict(pin=pin,arms=infer.ALL,deployable=infer.DEPLOYED,trajectories=len(ids),receipts=len(ledger),
              files={p.name:panel.sha(p) for p in out.glob("*.csv")},
              code={p.name:panel.sha(p) for p in Path(__file__).parent.glob("*.py")},
              stats=panel.sha(stats.__file__))
    (out/"audit.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print("complete",pin,flush=True)


if __name__=="__main__":
    b=Path(sys.argv[1])
    if len(sys.argv)==2:
        print(seal(b))
    else:
        score(b,Path(sys.argv[2]),sys.argv[3])
