"""Curator join. Check predictions and label commitments before scoring."""
from pathlib import Path
import json
import numpy as np
from . import seal,protocol as P,holdout,formal,laws,pack
from .ranges import read,sha

def verify_order(root,file,seed,count):
    order=read(root/"curator"/file)["order"]
    if not np.array_equal(order,np.random.default_rng(seed).permutation(count)):raise ValueError("order")
    return np.argsort(order)

def load(root,replay,pin):
    checked=seal.verify(replay,pin)
    commitments=seal.doc(replay/"query.json")["inventory"]
    commitments["Maze"]=seal.doc(replay/"stress"/"manifest.json")
    commitments["Windows"]=seal.doc(replay/"temporal"/"manifest.json")
    for name,ref in commitments.items():
        for field,ext,d in (("audit","json","audit"),("response","npz","answers")):
            if pack.get_digest(root/d/(name+"."+ext))!=ref[field]:
                raise ValueError(("label mismatch",name,field))
    inverse=verify_order(root,"permutation.npz",1500320,673)
    maze=verify_order(root,"maze_order.npz",7150023,96)+673
    y=[]
    initial=[]
    split=[]
    block=[]
    groups=[]
    for key in [*holdout.SIZES,"Maze"]:
        meta=seal.doc(root/"audit"/(key+".json"))
        extra=read(root/"wide"/(key+".npz"))
        group=meta["group"]
        ans=read(root/"answers"/(key+".npz"))
        if not np.array_equal(ans["group"],group)or not np.array_equal(extra["group"],group):
            raise ValueError("label order")
        n=len(group)
        if ans["y"].shape!=(n,16)or not np.isfinite(ans["y"]).all():raise ValueError("label shape")
        groups.extend(group)
        y.append(ans["y"])
        initial.extend(meta["initial"])
        if key in ("Acoustic","MoreWave"):
            block.extend("inclusions" if "inclusions" in g else "discontinuous"for g in group)
            split.extend(["pressure"]*n)
        elif key=="Maze":
            block.extend(map(str,extra["block"]))
            split.extend(["maze"]*n)
        else:
            block.extend(map(str,extra["block"]))
            split.extend(["official" if key=="RB"else "custom"]*n)
    windows=read(root/"answers"/"Windows.npz")
    if not np.array_equal(windows["group"],groups[:673])or windows["y"].shape!=(673,7,16):
        raise ValueError("time order")
    if not np.isfinite(windows["y"]).all():raise ValueError("invalid trajectory")
    inv=np.r_[inverse,maze]
    inputs={k:np.concatenate([P.design(replay,k),P.design(replay,k,True)])[inv]for k in P.PLANS}
    split=np.asarray(split)
    block=np.asarray(block)
    ref=dict(Pressure=split=="pressure",Thermal=split=="custom",Official=split=="official",
             AllThermal=np.isin(split,["official","custom"]),Maze=split=="maze",
             Inclusions=block=="inclusions",Discontinuous=block=="discontinuous")
    subsets={k:np.flatnonzero(v)for k,v in ref.items()}
    if list(map(len,subsets.values()))!=[400,133,140,273,96,200,200]:raise ValueError("size")
    if len(set(initial))!=535:raise ValueError("start count")
    return dict(response=np.concatenate(y).astype(float),windows=windows["y"].astype(float),
                initial=np.asarray(initial),block=block,subsets=subsets,inv=inv,root=replay,
                group=np.array(groups),inputs=inputs,pin=pin)

def policies(join,mode):
    k=673 if mode=="channel"else 769
    folder=join["root"]/"pred"/"policy"
    docs=[read(folder/f"{mode}_{i}.npz")for i in range(8)]
    return {name:np.stack([v[name][join["inv"][:k]]for v in docs])for name in docs[0]}

def readers(join,mode="both"):
    stage="main" if mode=="both"else"strict"
    arms=P.NEURAL if mode=="both" else P.STRICT
    out={};priors={}
    folder=join["root"]/"pred"
    for name in P.PLANS:
        idx=join["inv"]
        rows={}
        for arm in arms:
            single=[]
            base=[]
            for seed in P.SEEDS:
                key=formal.key(mode,name,seed,arm)
                data=read(folder/stage/(key+".npz"))
                single.append(data)
                meta=seal.doc(join["root"]/"weights"/stage/(key+".json"))
                base.append(meta["cal_rate"])
            rows[arm]={k:np.stack([d[k][idx]for d in single]).astype(float)for k in single[0]}
            priors[name,arm]=np.array(base)
        for kind in P.ANALYTIC:
            values=read(folder/"classical"/f"{mode}_{name}_{kind}.npz")
            for arm,m in values.items():
                rows[arm]=dict(raw=np.broadcast_to(m[idx].astype(float),(8,769,16)))
        if set(rows)!=set(arms+P.CLOSED):raise ValueError("baseline inventory")
        out[name]=rows
    return out,priors

def choose(rows,action,arm,field="raw"):
    a,b=[rows[n][arm][field]for n in P.PLANS]
    return np.where(action[:,:,None]==0,a,b)

def channelwise(rows,action,arm):
    p=choose(rows,action,arm)
    prob=choose(rows,action,arm,"prob")
    U=laws.dct().numpy().astype(float)
    return ((p@U)*(prob>=.5))@U.T

def select(action,table):
    # For arbitrary number of measurement plans. Do not pool outputs.
    s,n=action.shape
    return table[np.arange(s)[:,None],np.arange(n)[None],action]
