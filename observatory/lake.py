"""Retrospective source-only placement experiment. See LAKE.md."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import time
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import torch

from zero423.other_data import lake_groups, lake_layout, lake_split, order, digest

ACTIONS = (1, 3, 5)
COV = "lat lon elev_v6_m cos sin air7 air30 air90 wind sw".split()
FIXED = ("Fixed1", "Fixed3", "Fixed5")
INPUTS = ("all13k_profiles_packed.pt", "profiles.parquet", "lakes.parquet", "splits.parquet")
MODELS = ("Direct", "Residual", "Hybrid", "ExtraTrees", "Ridge", "Copy")
ZEROS = ("Direct", "ExtraTrees", "Ridge")
SEED = 9281


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(data):
    return (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def save(out, name, bits):
    path = out/name
    if path.exists():
        check(path.read_bytes() == bits, "refusing to replace " + name)
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(bits)
    return sha256(bits).hexdigest()


def pins(args):
    root = args.raw
    hashes = {f:digest(root/f) for f in INPUTS}
    hashes["meteorology_full10_13k.npz"] = digest(args.met)
    pilot = json.loads(args.pilot.read_bytes())
    check(pilot["input_hashes"] == hashes and len(set(pilot["exclude_entity_ids"])) == 150,
          "pilot or archive mismatch")
    return dict(source=hashes, pilot=digest(args.pilot), code=digest(__file__),
                historical_selection=digest(Path(__file__).parents[1]/"zero423"/"other_data.py"),
                plan=digest(Path(__file__).with_name("LAKE.md")))


def cohort(args):
    pilot = set(json.loads(args.pilot.read_bytes())["exclude_entity_ids"])
    ps,ls,sp = [pd.read_parquet(args.raw/f) for f in INPUTS[1:]]
    allowed = lake_groups(sp,ls,pilot)
    keep = (ps.one_site & ~ps.exceeds_known_site_depth
            & ~ps.duplicated(["group_id","site_id","day"],keep=False))
    loc = ["group_id","lat","lon","elev_v6_m","hl_hylak_id","hl_hylak_id_raw"]
    p = (ps[keep].merge(allowed,on="group_id",validate="m:1")
         .merge(ls[loc],on="group_id",validate="m:1").sort_values("profile_id"))
    packed = torch.load(args.raw/INPUTS[0],weights_only=True,mmap=True,map_location="cpu")
    for col,key in (("group_id","prof_group"),("day","prof_day"),("site_id","prof_site"),
                    ("original_depth_start","prof_starts"),("original_depth_end","prof_ends")):
        check(np.array_equal(p[col],packed[key].numpy()[p.profile_id]),col)
    depth = packed["depth"].numpy()
    old = set()
    rows = []
    for r in p.itertuples():
        a,b = r.original_depth_start,r.original_depth_end
        z = depth[a:b].astype(float)
        levels = np.unique(z[(z>0)&np.isfinite(z)])
        if len(levels)<8 or np.ptp(levels)<5 or (levels>6).sum()<3:
            continue
        discovery = r.train_eligible and r.time_split == "discovery"
        if discovery and lake_layout(levels,r.profile_id) is not None:
            old.add(int(r.entity_id))
        heights = levels[np.abs(levels[:,None]-ACTIONS).argmin(0)]
        if np.max(np.abs(heights-ACTIONS))>.5 or not (discovery or r.time_split=="late"):
            continue
        indices = [int(a + np.flatnonzero(z==h)[0]) for h in heights]
        rows.append([r.profile_id,*indices,*heights])
    check([sum(lake_split(i)==s for i in old) for s in ("train","val","test")]==[304,65,67],
          "historical 423 geometry changed")
    p = p.merge(pd.DataFrame(rows,columns="profile_id i1 i3 i5 d1 d3 d5".split()),
                on="profile_id",validate="1:1").sort_values("profile_id")
    source = p[p.entity_id.isin(old)&(p.time_split=="discovery")&p.train_eligible].copy()
    source["part"] = source.entity_id.map(lake_split)
    train = source[source.part=="train"]
    valid = source[source.part=="val"]
    test = p[~p.entity_id.isin(old)&(p.time_split=="late")]
    check(not set(test.entity_id)&(old|pilot), "historical overlap")
    check(max(train.year.max(),valid.year.max()) < test.year.min(), "time overlap")
    for first,second in ((train,valid),(train,test),(valid,test)):
        for key in ("profile_id","group_id","site_id","entity_id","hl_hylak_id","hl_hylak_id_raw"):
            check(not set(first[key].dropna())&set(second[key].dropna()), "shared "+key)
    return [t.reset_index(drop=True) for t in (train,valid,test)],packed


def weather(p, met):
    w,site,lat,lon,sw,months = met
    rows = []
    for r in p.itertuples():
        end = int(r.day)+7305
        stamp = pd.Timestamp(r.day,unit="D")
        cell = int(site[r.site_id])
        check(stamp.year==r.year and 90<=end<=len(w) and 0<=cell<w.shape[1],"date or site")
        check(abs(lat[cell]-r.lat)<1.26 and abs((lon[cell]-r.lon+180)%360-180)<1.26,"cell")
        u = w[end-90:end,cell].astype(float)/10
        check(abs(u).max()<100,"weather scale")
        phase = 2*np.pi*(stamp.dayofyear-1)/365.25
        rows.append([cell,np.cos(phase),np.sin(phase),*[u[-n:,0].mean() for n in (7,30,90)],
                     np.linalg.norm(u[-30:,1:],axis=1).mean(),sw[months[str(stamp.to_period("M")-1)],cell]])
    p["cell cos sin air7 air30 air90 wind sw".split()] = pd.DataFrame(rows)
    check(np.isfinite(p[COV]).all().all(),"external features")


def target_grid(p, depths):
    records = []
    for r in p.itertuples():
        a,b = r.original_depth_start,r.original_depth_end
        z = depths[a:b].astype(float)
        for h in np.unique(z[(z>6)&np.isfinite(z)]):
            records.append((r.Index,h))
    q = pd.DataFrame(records,columns=["row","z"])
    return q.join(p[["profile_id","entity_id","group_id","cell"]],on="row")


def read_deep(q, p, packed):
    # Only source processing and the separate scoring stage may call this.
    temp = packed["temp"].numpy()
    depth = packed["depth"].numpy()
    y = np.empty(len(q))
    for row, idx in q.groupby("row",sort=False).indices.items():
        a,b = p.loc[row,["original_depth_start","original_depth_end"]].to_numpy(dtype=int)
        z = depth[a:b].astype(float)
        for k in idx:
            y[k] = temp[a+np.flatnonzero(z==q.z.iat[k])].astype(float).mean()
    check(np.all(np.isfinite(y)) and y.min()>=-3 and y.max()<=45, "invalid deep response")
    return y


def weights(q, query=True):
    n = q.groupby("entity_id").group_id.transform("nunique")
    n = n * q.groupby(["entity_id","group_id"]).profile_id.transform("nunique")
    if query:
        n = n * q.groupby("profile_id").profile_id.transform("size")
    return 1./n.to_numpy(dtype=float)


def summaries(q, sqe):
    return q.assign(err=weights(q)*sqe).groupby("entity_id").err.sum()


def model(kind, x, y, wt):
    if kind == "ExtraTrees":
        reg = ExtraTreesRegressor(n_estimators=56,max_features=.85,min_samples_leaf=6,
                                  n_jobs=1,random_state=SEED)
    elif kind == "Ridge":
        return make_pipeline(StandardScaler(),Ridge(alpha=40.)).fit(x,y,ridge__sample_weight=wt)
    else:
        reg = HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,learning_rate=.07,
                                            l2_regularization=2.,min_samples_leaf=24,
                                            random_state=SEED,early_stopping=False)
    return reg.fit(x,y,sample_weight=wt)


def features(p, q, temperature, action=None):
    a = q.row.to_numpy()
    raw = np.column_stack((p[COV].to_numpy()[a], q.z, np.log1p(q.z)))
    if action is None:
        return raw
    observed = temperature[p["i"+str(action)].to_numpy()].astype(float)
    check(np.all(np.isfinite(observed)) and observed.min()>=-3 and observed.max()<=45,
          "invalid shallow observation")
    return np.column_stack((raw,p["d"+str(action)].to_numpy()[a], observed[a]))


def fit(x, y, wt, ranks):
    w = wt/wt.mean()
    return {kind:model(kind,x,y-x[:,-1] if kind=="Residual" else y,w)
            for kind in ranks if kind not in ("Copy","Hybrid")}


def forecast(regs, x, one):
    out = {k:m.predict(x) for k,m in regs.items()}
    if one:
        out["Copy"] = x[:,-1]
        out["Residual"] += x[:,-1]
        out["Hybrid"] = .5*(out["Direct"]+out["Residual"])
    return out


def crossfit(p, q, y, temp):
    ids = sorted(p.entity_id.unique(),key=lambda e:order(f"lake-h10-fold-{e}"))
    split = p.entity_id.map({e:i%3 for i,e in enumerate(ids)}).to_numpy()
    f = split[q.row.to_numpy()]
    oof = np.full((len(q),3),np.nan)
    wt = weights(q)
    for j,action in enumerate(ACTIONS):
        x = features(p,q,temp,action)
        for fold in range(3):
            tr = f!=fold
            r = fit(x[tr],y[tr],wt[tr],("Direct","Residual"))
            oof[~tr,j] = forecast(r,x[~tr],True)["Hybrid"]
    check(np.isfinite(oof).all(),"OOF")
    risk = pd.DataFrame((y[:,None]-oof)**2).groupby(q.row).mean().to_numpy()
    check(len(risk)==len(p),"missing training profiles")
    return risk


def policies(train, q, y, temp, test, best):
    ext = train[COV].to_numpy(dtype=float)
    query = test[COV].to_numpy(dtype=float)
    wt = weights(train,False)
    score = crossfit(train,q,y,temp)
    diffs = score - score[:,2:]
    rule = ExtraTreesRegressor(n_estimators=256,max_features=.8,min_samples_leaf=50,
                               n_jobs=1,random_state=SEED)
    rule.fit(ext,diffs,sample_weight=wt/wt.mean())
    risk = rule.predict(query)
    # Neighborhood covariances based exclusively on historical lake profiles.
    # Sensor spread and deep-mean variance reduction are distinct controls.
    scale = StandardScaler().fit(ext,sample_weight=wt)
    a = scale.transform(ext)
    b = scale.transform(query)
    dist = (b*b).sum(1,keepdims=True)+(a*a).sum(1)[None]-2*b@a.T
    bw = np.partition(dist,127,axis=1)[:,127].clip(.01)
    kernel = np.exp(-dist/bw[:,None])*wt[None]
    kernel /= kernel.sum(1,keepdims=True)
    shallow = temp[train[["i1","i3","i5"]].to_numpy()].astype(float)
    deep = pd.Series(y).groupby(q.row).mean().to_numpy()[:,None]
    mu = kernel@shallow
    var = kernel@(shallow*shallow)-mu*mu
    cov = kernel@(shallow*deep)-mu*(kernel@deep)
    reduction = cov*cov/(var+.1**2)
    n = len(query)
    out = {name:np.full(n,h) for name,h in zip(FIXED,ACTIONS)}
    out["Validation"] = np.full(n,best)
    out["Random"] = np.array([ACTIONS[order(f"lake-h10-rand-{i}")%3] for i in test.profile_id])
    out["Variance"] = np.array(ACTIONS)[var.argmax(1)]
    out["DeepVariance"] = np.array(ACTIONS)[reduction.argmax(1)]
    out["Target"] = np.array(ACTIONS)[risk.argmin(1)]
    return pd.DataFrame(out)


def meta(p,q):
    return dict(entities=int(p.entity_id.nunique()),groups=int(p.group_id.nunique()),
                profiles=len(p),queries=len(q),deep_entities=int(q[q.z>10].entity_id.nunique()),
                weather_cells=int(p.cell.nunique()),years=[int(p.year.min()),int(p.year.max())],
                selection=sha256(p[["profile_id","entity_id","group_id","i1","i3","i5"]]
                                 .to_numpy(dtype="<i8").tobytes()).hexdigest())


def pack(**items):
    buf = BytesIO()
    np.savez_compressed(buf,**items)
    return buf.getvalue()


def freeze(args):
    hashes = pins(args)
    train_valid_test,packed = cohort(args)
    train,val,test = train_valid_test
    with np.load(args.met,allow_pickle=False) as raw:
        met = [raw[k] for k in ("weather_daily_i2","site_cell_idx","cell_lats","cell_lons","dswrf")]
        met.append({str(m):i for i,m in enumerate(raw["months"])})
    for t in train_valid_test:
        weather(t,met)
    depths = packed["depth"].numpy()
    temp = packed["temp"].numpy()
    q,v,t = [target_grid(p,depths) for p in train_valid_test]
    counts = {key:meta(p,grid) for key,p,grid in zip(("train","val","test"),train_valid_test,(q,v,t))}
    print("Geometry",counts,flush=True)
    y = read_deep(q,train,packed)
    val_y = read_deep(v,val,packed)
    wt = weights(q)
    regressors, validation = {}, {}
    for action in (None,*ACTIONS):
        x = features(train,q,temp,action)
        regs = fit(x,y,wt,MODELS if action else ZEROS)
        regressors[action] = regs
        predictions = forecast(regs,features(val,v,temp,action),action is not None)
        validation[str(action)] = {k:float(np.sqrt(summaries(v,(pred-val_y)**2).mean()))
                                    for k,pred in predictions.items()}
        print("Validation",action,validation[str(action)],flush=True)
    best = min(ACTIONS,key=lambda d:validation[str(d)]["Hybrid"])
    best_zero = min(ZEROS,key=validation["None"].get)
    best_pair = min(((d,m) for d in ACTIONS for m in MODELS),key=lambda i:validation[str(i[0])][i[1]])
    choices = policies(train,q,y,temp,test,best)
    source_cells = set(train.cell)|set(val.cell)
    novel = ~test.entity_id.isin(test.loc[test.cell.isin(source_cells),"entity_id"])
    decision = dict(input=hashes,counts=counts,validation=validation,zero_winner=best_zero,
                    action_winner=best,model_winner=list(best_pair),versions=dict(numpy=np.__version__,
                    torch=torch.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),
                    weather_overlap=len(set(test.cell)&source_cells),
                    novel_entities=int(test.loc[novel,"entity_id"].nunique()),
                    action_counts={k:{str(d):int((choices[k]==d).sum()) for d in ACTIONS}
                                   for k in choices})
    files = {}
    files["decisions.csv"] = save(args.out,"decisions.csv",choices.to_csv(index=False,
                                                                            lineterminator="\n").encode())
    files["freeze.json"] = save(args.out,"freeze.json",encode(decision))
    print("Decisions sealed", files, flush=True)
    # Only now simulate each of the single-observation counterfactuals.
    # Fixed methods, no updating from other agents or other test profiles.
    # Each action-specific estimator reads its designated column and no others.
    predictions = {}
    for action,reg in regressors.items():
        values = forecast(reg,features(test,t,temp,action),action is not None)
        for name,arr in values.items():
            key = "Zero" if action is None else "Fixed"+str(action)
            predictions[key+"_"+name] = arr
    for mode in MODELS:
        for policy in choices:
            if policy in FIXED:
                continue
            prediction = np.full(len(t),np.nan)
            for depth in ACTIONS:
                rows = choices[policy].to_numpy()[t.row.to_numpy()]==depth
                prediction[rows] = predictions["Fixed"+str(depth)+"_"+mode][rows]
            predictions[policy+"_"+mode] = prediction
    check(all(np.isfinite(a).all() for a in predictions.values()),"prediction validation")
    files["predictions.npz"] = save(args.out,"predictions.npz",pack(**predictions))
    files["grid.npz"] = save(args.out,"grid.npz",pack(z=t.z.to_numpy(),
        entity=t.entity_id.to_numpy(),profile=t.profile_id.to_numpy(),group=t.group_id.to_numpy(),
        cell=t.cell.to_numpy(dtype=int),novel=novel.to_numpy()[t.row.to_numpy()]))
    save(args.out,"seal.json",encode(files))
    print("Predictions sealed",len(predictions),files,flush=True)


def components(test, entities):
    # Weather-cell clusters can be many-to-many. Join connected components.
    root = {i:i for i in entities}
    def top(i):
        while i != root[i]:
            i = root[i]
        return i
    for _,t in test[test.entity_id.isin(entities)].groupby("cell"):
        ids = sorted(t.entity_id.unique())
        for i in ids[1:]:
            root[top(i)] = top(ids[0])
    return np.unique([top(e) for e in entities],return_inverse=True)[1]


def bootstrap(x, labels):
    rng = np.random.default_rng(SEED)
    n = int(labels.max())+1
    w = rng.multinomial(n, np.full(n,1/n),size=10000)[:,labels].astype(float)
    return (w@x)/w.sum(axis=1,keepdims=True)


def compare(raw, q, pred, subset, winners):
    keys = sorted(pred)
    selected = raw[raw.profile_id.isin(q.profile_id)]
    entity = np.sort(q.entity_id.unique())
    clust = components(selected,entity)
    mse = np.column_stack([summaries(q, pred[k]).to_numpy() for k in keys])
    check(len(mse)==len(entity),"entity alignment")
    table = pd.DataFrame(mse,columns=keys)
    table.insert(0,"entity_no",np.arange(len(entity)))
    table.insert(0,"weather_component",clust)
    table.insert(0,"subset",subset)
    all_rows, paired = [], []
    avg = mse.mean(0)
    per_lake = bootstrap(mse,np.arange(len(entity)))
    per_weather = bootstrap(mse,clust)
    for i,key in enumerate(keys):
        all_rows.append(dict(subset=subset,method=key,entities=len(entity),
                             profiles=int(q.profile_id.nunique()),queries=len(q),
                             components=len(set(clust)),rmse_C=float(np.sqrt(avg[i]))))

    primary = "Target_Hybrid"
    fixed = "Validation_Hybrid"
    best_pair = "Fixed%d_%s"%tuple(winners["model_winner"])
    best_zero = "Zero_"+winners["zero_winner"]
    sets = [(primary,fixed,[fixed]),(primary,best_zero,[best_zero]),
            (fixed,best_zero,[best_zero]),(primary,"ValBestPair",[best_pair]),
            (primary,"BestOtherHybrid",[k for k in keys if k.endswith("_Hybrid") and k!=primary]),
            (primary,"BestOtherAll",[k for k in keys if k!=primary])]
    sets += [(primary,k,[k]) for k in keys if k!=primary and k not in (fixed,best_zero)]
    sets += [("Fixed5_Hybrid","Fixed1_Hybrid",["Fixed1_Hybrid"])]
    for a,tag,others in sets:
        i = keys.index(a)
        js = np.array([keys.index(k) for k in others])
        winner = int(js[avg[js].argmin()])
        def effect(values):
            return 100*(1-np.sqrt(values[...,i]/values[...,js].min(-1)))
        ci = np.quantile(effect(per_lake),[.025,.975])
        wc = np.quantile(effect(per_weather),[.025,.975])
        paired.append(dict(subset=subset,method=a,comparison=tag,control=keys[winner],
            model_rmse_C=float(np.sqrt(avg[i])),ref_rmse_C=float(np.sqrt(avg[winner])),
            gain_pct=float(effect(avg)),lake_lo95=ci[0],lake_hi95=ci[1],weather_lo95=wc[0],
            weather_hi95=wc[1],wins=int((mse[:,i]<mse[:,winner]).sum()),
            ties=int((mse[:,i]==mse[:,winner]).sum()),n=len(entity),components=int(clust.max()+1)))
    return all_rows,paired,table


def score(args):
    out = args.out
    files = json.loads((out/"seal.json").read_bytes())
    for name,sha in files.items():
        check(digest(out/name)==sha,"changed freeze file "+name)
    frozen = json.loads((out/"freeze.json").read_bytes())
    check(pins(args)==frozen["input"],"changed source or code")
    (_,_,test),packed = cohort(args)
    with np.load(args.met,allow_pickle=False) as m:
        test["cell"] = m["site_cell_idx"][test.site_id].astype(int)
    t = target_grid(test,packed["depth"].numpy())
    with np.load(out/"grid.npz",allow_pickle=False) as g:
        for a,b in (("z","z"),("profile","profile_id"),("group","group_id"),
                    ("entity","entity_id"),("cell","cell")):
            check(np.array_equal(t[b].to_numpy(),g[a]), "target mismatch "+a)
        novel = g["novel"]
    y = read_deep(t,test,packed)
    with np.load(out/"predictions.npz",allow_pickle=False) as recorded:
        sq = {k:(recorded[k]-y)**2 for k in recorded.files}
    stats, effects, by_lake = [], [], []
    for subset,keep in (("all",t.z>6),("below10",t.z>10),("new_weather",novel)):
        sel = t.loc[keep].reset_index(drop=True)
        methods = {k:err[keep] for k,err in sq.items()}
        point,pairs,table = compare(test,sel,methods,subset,frozen)
        stats.extend(point)
        effects.extend(pairs)
        by_lake.append(table)
        print(subset, json.dumps(pairs[:6]), flush=True)
    scored = {}
    for name,frame in (("summary.csv",pd.DataFrame(stats)),("effects.csv",pd.DataFrame(effects)),
                       ("entities.csv",pd.concat(by_lake,ignore_index=True))):
        scored[name] = save(out,name,frame.to_csv(index=False,lineterminator="\n").encode())
    save(out,"audit.json",encode(dict(scored=scored,seal_sha256=digest(out/"seal.json"),
         comparison="Target_Hybrid vs Validation_Hybrid on all",draws=10000,unit="lake",
         sensitivity="connected components sharing reanalysis cells",pointwise=True,
         conditional_on="source models, grouped folds, probe policies")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","score"))
    for name in ("raw","met","pilot","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    t = time.monotonic()
    (freeze if args.stage=="freeze" else score)(args)
    print(args.stage, "seconds",round(time.monotonic()-t,2),flush=True)


if __name__ == "__main__":
    main()
