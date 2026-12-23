"""Join frozen H17 forecasts to quarantined records at the independent curator."""
from pathlib import Path
import json
import numpy as np
from . import matrix as B,seal,cohort
from ..h15 import pack
from ..h15.ranges import read,sha
from ..h16.outcomes import policy

def split(n=1084):
    if n!=1084:raise ValueError("H17 length")
    ids=np.arange(n)
    return dict(Pressure=ids[:600],Inclusions=ids[:200],Discontinuous=ids[200:400],
                Maze=ids[400:600],Ordinary=ids[:400],Thermal=ids[600:])

def load(root,replay,pin):
    proof=seal.verify(replay,pin)
    inv=B.manifest(replay)
    if inv["identity"]!=pack.get_digest(root/"cohort.json"):raise ValueError("cohort changed")
    m=cohort.doc(root/"cohort.json")
    if (m["prior"],m["unique_pressure"],m["runs"],m["windows"])!=(1424,600,22,22):
        raise ValueError("independent units")
    dist={}
    marks={"pressure":"43e55febd4cffec75038ca87feee3d01806b0d152783f5df9e58452923df631a",
           "thermal":"18e1318acf768c7a746dc0534cafbf9ee637fb2ae657db2949cdc21d51213cbf"}
    for part,pin_doc in marks.items():
        index=root/"distance"/(part+".json")
        if pack.get_digest(index)!=pin_doc:raise ValueError("diagnostic digest "+part)
        d=cohort.doc(index)
        if d["cohort"]!=inv["identity"]:raise ValueError("diagnostic identity")
        dist[part]=d["files"]
    xs=[];ys=[];hidden=[];units=[];block=[];time=[];condition=[];window=[]
    for sub,key,q,x in cohort.items(root):
        if q!=m["entries"][key]:raise ValueError("wrong row "+key)
        f=root/sub/"reference"/(key+".npz")
        if sha(f.read_bytes())!=q["response"]:raise ValueError("outcome "+key)
        d=read(f)
        pressure=sub=="materials"
        part="pressure"if pressure else"thermal"
        field=root/"distance"/part/(key+".npz")
        if sha(field.read_bytes())!=dist[part][key]:raise ValueError("replay "+key)
        h=read(field)["h"]
        if h.shape!=(5,10,10)or not np.array_equal(h[-1,3:7,3:7].ravel(),d["y"]):
            raise ValueError(("inconsistent endpoint",key))
        if pressure:
            block.append(q["group"])
            units.append(q["initial"])
        else:
            block.append("confined")
            units.append(q["name"])
            ra,pr=map(float,q["name"].split("_")[1:])
            condition.append((ra,pr))
            window.append(q["position"])
            t=d["time"]
            if t.shape!=(10,)or not (np.diff(t)>0).all():raise ValueError("thermal time")
            time.append(t)
        xs.append(x)
        ys.append(d["y"])
        hidden.append(h)
    if len(set(units))!=622 or len(units)!=1084 or len(condition)!=484:
        raise ValueError("wrong count")
    groups,counts=np.unique(units[600:],return_counts=True)
    if not (counts==22).all():raise ValueError("unbalanced windows")
    if block!=["inclusions"]*200+["discontinuous"]*200+["maze"]*200+["confined"]*484:
        raise ValueError("family order")
    inverse=np.argsort(cohort.permutation())
    inputs={name:np.vstack([x[name]for x in xs])for name in B.PLANS}
    for k,x in inputs.items():
        if not np.array_equal(x,B.design(replay,k)[inverse]):raise ValueError("input order "+k)
    y=np.stack(ys).astype(float)
    hidden=np.stack(hidden).astype(float)
    if y.shape!=(B.QUERY_N,16)or not np.isfinite(hidden).all():raise ValueError("labels")
    return dict(root=replay,response=y,inputs=inputs,inv=inverse,proof=proof,seal=pin,
                units=np.array(units),subsets=split(),block=np.array(block),hidden=hidden,
                condition=np.array(condition),time=np.array(time),window=np.array(window))

def stage_for(mode):
    return next(s for s in B.STAGES if mode in B.stages(s))

def pull(join,mode,arm,field=False):
    stage=stage_for(mode)
    views={}
    for layout in B.PLANS:
        docs=[];rates=[]
        for seed in B.SEEDS:
            key=B.key(mode,layout,seed,arm)
            if field:
                docs.append(read(join["root"]/f"pred/field/{key}.npz"))
            else:
                docs.append(read(join["root"]/f"pred/{stage}/{key}.npz"))
                rates.append(seal.doc(join["root"]/f"weights/{stage}/{key}.json")["cal_rate"])
        tab={k:np.stack([v[k][join["inv"]]for v in docs]).astype(float)for k in docs[0]}
        if not field:tab["rate"]=np.broadcast_to(np.asarray(rates)[:,None],tab["raw"].shape)
        views[layout]=tab
    return views

def classic(join,mode):
    p=join["root"]/"pred/classical"
    for name in B.ANALYTIC:
        data={k:read(p/f"{mode}_{k}_{name}.npz")for k in B.PLANS}
        for arm in data[B.PLANS[0]]:
            yield arm,{k:dict(raw=np.broadcast_to(v[arm][join["inv"]].astype(float),
                        (8,B.QUERY_N,16)))for k,v in data.items()}

def choose(values,action):
    a,b=[values[k]for k in B.PLANS]
    return {k:np.where((action==0).reshape(action.shape+(1,)*(a[k].ndim-2)),a[k],b[k])for k in a}
