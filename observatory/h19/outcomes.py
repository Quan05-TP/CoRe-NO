"""Verify frozen H19 reports before opening the curator-only response stores."""
from pathlib import Path
import json
import numpy as np
from . import matrix as B,seal,cohort
from ..h15 import pack
from ..h15.ranges import read,sha
from ..h16.outcomes import policy

def split(n=1140):
    if n!=B.QUERY_N:raise ValueError("H19 length")
    ids=np.arange(n)
    return dict(Layer=ids[:240],Gauss=ids[240:480],Forced=ids[480:680],Volume=ids[680:840],
                Pressure=ids[840:],Ordinary=ids[840:1040],Inclusions=ids[840:940],
                Discontinuous=ids[940:1040],Maze=ids[1040:])

def load(root,replay,pin):
    proof=seal.verify(replay,pin)
    inv=B.manifest(replay)
    if inv["identity"]!=pack.get_digest(root/"cohort.json"):raise ValueError("cohort changed")
    m=cohort.doc(root/"cohort.json")
    if m["prior"]!=[256,440,20,2624]or m["units"]!=[480,200,20,300]or m["sizes"]!=list(cohort.SIZES):
        raise ValueError("independent units")
    xs=[];ys=[];hidden=[];units=[];block=[];shard=[]
    for group,key,n,q,x in cohort.items(root):
        sid=group+"/"+key
        if m["entries"][sid]!=dict(n=n,record=q):raise ValueError("wrong row "+key)
        f=root/group/"reference"/(key+".npz")
        if sha(f.read_bytes())!=q["response"]:raise ValueError("outcome "+key)
        h=read(f)["delta"].reshape(n,6,10,10)
        if h.dtype!=np.float32 or not np.isfinite(h).all():raise ValueError(("delta",key))
        answer=h[:,-1,3:7,3:7].reshape(n,16)
        if group=="materials":
            block.append(q["group"])
            units.append(q["initial"])
            shard.append(q["group"]+"/"+str(q["archive"]))
        elif group=="Forced":
            block.extend([group]*n)
            units.extend(q["drivers"])
            shard.extend(["Forced/"+key]*n)
        elif group=="Volume":
            block.extend([group]*n)
            units.extend([q["start"]]*n)
            shard.extend(["Volume/"+key]*n)
        elif group in ("Wave-Layer","Wave-Gauss"):
            block.append(group)
            units.append(q["initial"])
            # Single official shard. Use start as the only resampling unit.
            shard.append(group)
        else:raise ValueError(group)
        xs.append(x)
        ys.append(answer)
        hidden.append(h)
    groups=["Wave-Layer","Wave-Gauss","Forced","Volume","inclusions","discontinuous","maze"]
    if block!=np.repeat(groups,cohort.SIZES).tolist():raise ValueError("panels")
    if len(set(units))!=1000 or len(set(shard))!=68:raise ValueError("units")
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
        tab={k:np.stack([v[k][join["inv"]]for v in docs]).astype(float)for k in docs[0]if k!="equivalent"}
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
