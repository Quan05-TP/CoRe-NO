"""Verify frozen H18 reports before joining the four curator-only response stores."""
from pathlib import Path
import json
import numpy as np
from . import matrix as B,seal,cohort
from ..h15 import pack
from ..h15.ranges import read,sha
from ..h16.outcomes import policy

FIELDS={"materials":"c15b73e4eba3b10063e6bf9c6692143c2db8d98c7e6015b41d21ec7aa821f9f5",
       "forced":"44f44d0109e10fa03a7b03df9caa42049e0cd8de9ae68d8810daa1b598757f1b",
       "volume":"8b2a0586237ed34eb7333d3642e7757556ee8528b02eb71a91189c9a550ed2c4",
       "smoke":"c8a6b6e73fe771566576acf6106a07c1cdca207332ea17a9c6d9a71b12d471bb"}

def split(n=1112):
    if n!=B.QUERY_N:raise ValueError("H18 length")
    ids=np.arange(n)
    return dict(Pressure=ids[:600],Inclusions=ids[:200],Discontinuous=ids[200:400],
                Maze=ids[400:600],Ordinary=ids[:400],Forced=ids[600:800],
                Volume=ids[800:960],Smoke=ids[960:])

def load(root,replay,pin):
    proof=seal.verify(replay,pin)
    inv=B.manifest(replay)
    if inv["identity"]!=pack.get_digest(root/"cohort.json"):raise ValueError("cohort changed")
    m=cohort.doc(root/"cohort.json")
    if (m["prior_pressure"],m["prior_drivers"])!=(2024,240)or m["sizes"]!=list(cohort.SIZES):
        raise ValueError("independent units")
    dist={}
    for part,hash_value in FIELDS.items():
        index=root/"distance"/(part+".json")
        if pack.get_digest(index)!=hash_value:raise ValueError("diagnostic digest "+part)
        d=cohort.doc(index)
        if d["identity"]!=inv["identity"]:raise ValueError("diagnostic identity")
        dist.update(d["files"])
    if set(dist)!=set(m["entries"]):raise ValueError("incomplete truth")
    xs=[];ys=[];hidden=[];units=[];block=[];shard=[]
    for group,key,n,q,x in cohort.items(root):
        sid=group+"/"+key
        if m["entries"][sid]!=dict(n=n,record=q):raise ValueError("wrong row "+key)
        f=root/group/"reference"/(key+".npz")
        if sha(f.read_bytes())!=q["response"]:raise ValueError("outcome "+key)
        answer=read(f)["y"].reshape(n,16)
        field=root/"distance"/group/(key+".npz")
        if sha(field.read_bytes())!=dist[sid]:raise ValueError("replay "+key)
        h=read(field)["delta"]
        if h.shape!=(n,6,10,10)or not np.array_equal(h[:,-1,3:7,3:7].reshape(n,16),answer):
            raise ValueError(("inconsistent endpoint",key))
        if group=="materials":
            block.append(q["group"])
            units.append(q["initial"])
            shard.append(q["group"]+"/"+str(q["archive"]))
        elif group=="forced":
            block.extend([group]*n)
            units.extend(q["drivers"])
            shard.extend([key]*n)
        elif group=="volume":
            block.extend([group]*n)
            units.extend([q["start"]]*n)
            shard.extend([sid]*n)
        elif group=="smoke":
            block.append(group)
            units.append(q["archive"])
            shard.append(q["archive"])
        else:raise ValueError(group)
        xs.append(x)
        ys.append(answer)
        hidden.append(h)
    groups=["inclusions","discontinuous","maze","forced","volume","smoke"]
    if block!=np.repeat(groups,cohort.SIZES).tolist():raise ValueError("panels")
    if len(set(units))!=839 or len(set(shard))!=85:raise ValueError("units")
    inverse=np.argsort(cohort.permutation())
    inputs={name:np.vstack([x[name]for x in xs])for name in B.PLANS}
    for k,x in inputs.items():
        if not np.array_equal(x,B.design(replay,k)[inverse]):raise ValueError("input order "+k)
    y=np.concatenate(ys).astype(float)
    seq=np.concatenate(hidden).astype(float)
    if y.shape!=(B.QUERY_N,16)or not np.isfinite(seq).all():raise ValueError("labels")
    return dict(root=replay,response=y,inputs=inputs,inv=inverse,proof=proof,seal=pin,
                units=np.array(units),subsets=split(),block=np.array(block),shard=np.array(shard),
                hidden=seq[:,[0,2,3,4,5]],sequence=seq)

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
