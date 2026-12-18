"""Post-score pair diagnostics using physical observations before normalization.

python -B -m chronos.ambiguity RAW OUT --tasks CFD Acoustic RB

For a fixed pair let d be the RMS distance between the sensor vectors.
If the allowed additive measurement noise has RMS radius at least d/2,
their midpoint is a possible measurement of either field. At that point
every deterministic decoder has worst-case response RMSE at least half the
distance between the two target patches. The two-response midpoint attains
that radius for the pair. In the per-frame noise model replace d by the
largest frame RMS distance. This bound is for the finite test family,
not expected clean prediction error. All layouts are compared on the same
pairs. The test labels in this file are for diagnostics after scoring only.
"""
import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


LAYOUTS = ("small","one","three")
TASKS = ("CFD","Acoustic","RB","RBv")
EPS = (0.,.01,.025,.05,.1,.2,.3,.5,1.)


def _read(path, seen, pins):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or linked input "+path.name)
    raw = path.read_bytes()
    pins[path.name] = hashlib.sha256(raw).hexdigest()
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        x,y,g = data["x"],data["y"],data["group"]
    if (g.ndim != 1 or g.dtype.kind not in "US" or len(g)<2 or len(set(g))!=len(g)
            or x.shape != (len(g),3,20,20) or y.shape != (len(g),100)
            or x.dtype.kind!="f" or y.dtype.kind!="f" or not np.isfinite(x).all()
            or not np.isfinite(y).all() or x[:,:,5:15,5:15].any()):
        raise ValueError("invalid panel "+path.name)
    g = g.astype(str)
    if seen.intersection(g) or not all(s.strip() for s in g):
        raise ValueError("overlapping or empty trajectory identifier")
    seen.update(g)
    return x.astype(float).reshape(len(g),3,400),y.astype(float),g


def _masks(indices):
    out = {}
    for name in LAYOUTS:
        ids = np.asarray(indices(name))
        n = 75 if name=="one" else 25
        if (ids.shape!=(n,) or ids.dtype.kind not in "iu" or len(set(ids))!=n
                or (ids<0).any() or (ids>=400).any()
                or ((ids//20>=5)&(ids//20<15)&(ids%20>=5)&(ids%20<15)).any()):
            raise ValueError("invalid fixed exterior sensors")
        out[name] = ids
    if set(out["small"])!=set(out["three"]):
        raise ValueError("small/three sensor sites must agree")
    return out


def _views(x, sensors):
    return {name:x[:,slice(None) if name=="three" else slice(-1,None),ids]
            for name,ids in sensors.items()}


def _scale(z):
    # Average the across-trajectory variance of each site in its own units.
    s = float(np.sqrt(z.var(0).mean()))
    if not np.isfinite(s) or s<=0:
        raise ValueError("degenerate training scale")
    return s


def _rms(z):
    return np.sqrt(np.mean(np.square(z),axis=-1))


def _neighbors(task, ids, tx, ty, training, queries, y, k):
    """The observation metric alone determines nearest-neighbor membership."""
    rows = []
    for name in LAYOUTS:
        dist = _rms((queries[name][:,None]-training[name][None]).reshape(len(y),len(ty),-1))
        for i,g in enumerate(ids):
            d = dist[i]
            # Average over exact ties, including ties at the kth order statistic.
            nn = d==d.min()
            nearby = d<=np.partition(d,k-1)[k-1]
            labels = ty[nearby]
            mean = labels.mean(0)
            rows.append(dict(task=task,layout=name,query=g,reference=tx[d.argmin()],
                             exact_ties=int(nn.sum()),neighbor_count=int(nearby.sum()),
                             exterior_rms=float(d.min()),
                             response_rms=float(_rms(ty[nn]-y[i]).mean()),
                             spread=float(np.sqrt(labels.var(0,ddof=1).mean())),
                             mean_error=float(_rms(mean-y[i]))))
    return rows


def _uncertainty(task, val, test, yscale):
    """Calibrated neighborhood balls for a diagnostic kNN mean predictor."""
    out=[]
    for name in LAYOUTS:
        select = lambda rows:[r for r in rows if r["layout"]==name]
        va,te = select(val),select(test)
        k = (9*(len(va)+1)+9)//10
        for local in (False,True):
            def scores(rows):
                err = np.array([r["mean_error"] for r in rows])
                spread = np.array([r["spread"] for r in rows])
                scale = np.maximum(spread,1.e-6*yscale) if local else np.ones(len(rows))
                return err,scale
            e,s = scores(va)
            err,scale = scores(te)
            q = float(np.sort(e/s)[k-1]) if k<=len(va) else None
            radii = np.full(len(te),np.inf) if q is None else q*scale
            out.append(dict(task=task,layout=name,rule="local" if local else "constant",
                            validation=len(va),test=len(te),rank=k,finite=q is not None,
                            coverage=float(np.mean(err<=radii)),rmse=float(err.mean()),
                            mean_radius=None if q is None else float(radii.mean()),
                            mean_spread=float(np.mean([r["spread"] for r in te])),
                            median_neighbor_response=float(np.median([r["response_rms"] for r in te]))))
    return out


def _pairs(task, g, queries, y, xscale, yscale):
    i,j = np.triu_indices(len(g),1)
    gap = _rms(y[i]-y[j])
    dx = {name:_rms(v[i]-v[j]) for name,v in queries.items()}
    radius = {name:dist[:,0]/2 for name,dist in dx.items()}
    radius["three"] = _rms(dx["three"])/2
    radius["per_frame"] = dx["three"].max(1)/2
    rows=[]
    for h,(a,b) in enumerate(zip(i,j)):
        row = dict(task=task,first=g[a],second=g[b],response_rms=gap[h],
                   response_sigma=gap[h]/yscale,lower_bound=gap[h]/2)
        row.update({f"three_frame_{t}_rms":dx["three"][h,t] for t in range(3)})
        row.update({f"{name}_noise":r[h] for name,r in radius.items()})
        rows.append(row)
    bounds,changes=[],[]
    for eps in EPS:
        level = xscale*eps
        indist = {name:r<=level for name,r in radius.items()}
        key = dict(task=task,epsilon=eps,physical_epsilon=level,pairs=len(i))
        for name,keep in indist.items():
            best = int(np.argmax(np.where(keep,gap,-1))) if keep.any() else None
            bnd = 0. if best is None else gap[best]/2
            bounds.append(dict(**key,layout=name,feasible=int(keep.sum()),
                               queries=len(set(i[keep])|set(j[keep])),
                               lower_bound=bnd,lower_bound_sigma=bnd/yscale,
                               first=None if best is None else g[i[best]],
                               second=None if best is None else g[j[best]],
                               required_noise=None if best is None else radius[name][best]))
        for source in ("small","one"):
            for target in ("three","per_frame"):
                for threshold in (0.,1.):
                    # The response gate is diagnostic only. It never changes a model.
                    gate = gap>=threshold*yscale
                    a,b = indist[source]&gate,indist[target]&gate
                    lost,new = a&~b,b&~a
                    changes.append(dict(**key,source=source,target=target,min_response_sigma=threshold,
                                        before=int(a.sum()),after=int(b.sum()),
                                        separated=int(lost.sum()),newly_ambiguous=int(new.sum()),
                                        separated_fraction=float(lost.sum()/a.sum()) if a.any() else None))
    return rows,bounds,changes


def run(raw, out, tasks=("CFD","Acoustic","RB"), indices_fn=None):
    if indices_fn is None:
        from .panel import indices
        indices_fn = indices
    raw,out = Path(raw),Path(out)
    if (not tasks or len(set(tasks))!=len(tasks) or not set(tasks)<=set(TASKS)
            or out.exists() or out.is_symlink()):
        raise ValueError("expected distinct tasks and a fresh output directory")
    sensors = _masks(indices_fn)
    pins,scales={},{}
    tables = {key:[] for key in ("neighbors","uncertainty","pairs","bounds","changes")}
    for task in tasks:
        seen = set()
        train,val,test = [_read(raw/f"{task}.{s}.npz",seen,pins) for s in ("train","val","test")]
        x,y,g = train
        tr,va,te = [_views(z[0],sensors) for z in (train,val,test)]
        xs,ys = _scale(tr["small"]),_scale(y)
        scales[task]=dict(exterior=xs,response=ys)
        k = min(16,len(g))
        nv = _neighbors(task,val[2],g,y,tr,va,val[1],k)
        nt = _neighbors(task,test[2],g,y,tr,te,test[1],k)
        tables["neighbors"].extend(nt)
        tables["uncertainty"].extend(_uncertainty(task,nv,nt,ys))
        for name, rows in zip(("pairs","bounds","changes"),_pairs(task,test[2],te,test[1],xs,ys)):
            tables[name].extend(rows)
    info=dict(tasks=tasks,inputs=pins,scales=scales,epsilon=EPS,
              sensors={k:v.tolist() for k,v in sensors.items()},
              code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              numpy=np.__version__,protocol=__doc__,files={},notes=[
                  "One is 75 last-frame readings. Small is 25. Three uses those 25 sites on three frames.",
                  "Per_frame evaluates the same three observations with a per-frame RMS noise cap.",
                  "All layouts use one training scale from the last frame at the small sites.",
                  "Responses use a separate training RMS site standard deviation.",
                  "Pairs exhaust the unordered test pairs. These dependent counts are descriptive.",
                  "Separation means the former pair is no longer feasible. Other pairs may newly overlap.",
                  "A zero lower bound without feasible pairs is vacuous.",
                  "Nearest distances and response RMS are raw physical values. Ties are averaged.",
                  "Uncertainty concerns a 16-neighbor training mean with validation rank ceil(.9*(n+1)).",
                  "These post-score diagnostics use target-family training or validation examples.",
                  "They cannot be used by the transfer predictor. Coverage presumes exchangeability."])
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"result"
        stage.mkdir()
        for key,rows in tables.items():
            path = stage/(key+".csv")
            with path.open("x",encoding="utf8",newline="") as f:
                w = csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            info["files"][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        (stage/"audit.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf8")
        stage.rename(out)
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--tasks",nargs="+",default=list(TASKS[:3]),choices=TASKS)
    print(run(**vars(p.parse_args()))["scales"])
