"""Independent, offline join of labels to precommitted blind predictions."""
import numpy as np,json
from pathlib import Path
from . import seal,blind_protocol as B,cases
from observatory.h15 import pack
from observatory.h15.ranges import sha,read

def load(root,replay,pin):
    # Check every output and training identity before reading even metadata
    # from the response archive. No individual test outcomes are inputs.
    proof=seal.verify(replay,pin)
    inv=seal.doc(replay/"blind/manifest.json")
    path=root/"index/manifest.json"
    if inv["identity"]!=pack.get_digest(path):raise ValueError("wrong cohort")
    records=seal.doc(path)
    if (records["pressure"],records["heating"],records["temp_starts"])!=(800,200,1):
        raise ValueError("inventory")
    y=[]
    groups=[]
    family=[]
    units=[]
    files=[]
    xs=[]
    for key,info,x in cases.acoustic_cases(root):
        target=root/"reference"/(key+".npz")
        if info!=records["entries"][key]or sha(target.read_bytes())!=info["response"]:
            raise ValueError("pressure "+key)
        xx=read(target)["y"]
        if xx.shape!=(16,):raise ValueError("bad y")
        y.append(xx[None])
        xs.append(x)
        groups.append(key)
        family.append(info["kind"])
        units.append(info["initial"])
        files.append(info["kind"]+"-"+str(info["k"]))
    timing=[]
    amp=[]
    for key,info,x in cases.thermal_cases(root,"test"):
        target=root/"reference"/(key+".npz")
        if info!=records["entries"][key] or sha(target.read_bytes())!=info["response"]:
            raise ValueError("temperature "+key)
        data=read(target)
        if data["y"].shape!=(5,16):raise ValueError("shape")
        y.append(data["y"])
        xs.append(x)
        units.extend(info["drivers"])
        groups.extend([key+"/"+str(i)for i in range(5)])
        family.extend(["VariableHeat"]*5)
        files.extend([key]*5)
        timing.extend(data["t"][:,-3:].tolist())
        params=seal.doc(root/"index"/"test"/("dedalus"+str(int(key[-2:]))+".json"))
        for row,driver in zip(params,info["drivers"]):
            if sha(np.asarray(row["p"],float).tobytes())!=driver:raise ValueError("forcing control")
            amp.append(row["p"][-1])
    y=np.vstack(y).astype("f8")
    u=np.asarray(units)
    if y.shape!=(1000,16)or len(set(u))!=1000 or len(set(groups))!=1000:
        raise ValueError("response")
    inverse=np.argsort(np.random.default_rng(cases.PERMUTE).permutation(B.QUERY_N))
    inputs={}
    for k in B.PLANS:
        x=np.vstack([row[k]for row in xs])
        if not np.array_equal(x,B.design(replay,k)[inverse]):raise ValueError("order")
        inputs[k]=x
    ids=np.arange(1000)
    if list(family)!=["inclusions"]*400+["discontinuous"]*400+["VariableHeat"]*200:
        raise ValueError("family")
    subsets=dict(Pressure=ids[:800],Inclusions=ids[:400],Discontinuous=ids[400:800],
                 Thermal=ids[800:])
    return dict(root=replay,response=y,inputs=inputs,inv=inverse,proof=proof,seal=pin,
                units=u,subsets=subsets,block=np.asarray(family),files=np.asarray(files),
                time=np.array(timing),amplitude=np.array(amp),groups=np.array(groups))

def stage_for(mode):
    return next(s for s in B.STAGES if mode in B.stages(s))

def policy(join,mode):
    path=join["root"]
    docs=[read(path/f"pred/policy/{mode}_{slot}.npz")for slot in range(8)]
    avg=[seal.doc(path/f"weights/policy/{mode}_{slot}.json")["design_avg"]for slot in range(8)]
    return dict(design=np.asarray(avg),**{k:np.stack([d[k][join["inv"]]for d in docs])for k in docs[0]})

def pull(join,mode,arm):
    stage=stage_for(mode)
    values={}
    for layout in B.PLANS:
        docs=[]
        rates=[]
        for s in B.SEEDS:
            key=B.key(mode,layout,s,arm)
            docs.append(read(join["root"]/f"pred/{stage}/{key}.npz"))
            rates.append(seal.doc(join["root"]/f"weights/{stage}/{key}.json")["cal_rate"])
        tab={k:np.stack([v[k][join["inv"]]for v in docs]).astype(float) for k in docs[0]}
        tab["rate"]=np.broadcast_to(np.asarray(rates)[:,None],tab["raw"].shape)
        values[layout]=tab
    return values

def classic(join,mode):
    p=join["root"]/"pred/classical"
    for key in B.ANALYTIC:
        rows={k:read(p/f"{mode}_{k}_{key}.npz")for k in B.PLANS}
        for arm in rows[B.PLANS[0]]:
            yield arm,{layout:dict(raw=np.broadcast_to(tab[arm][join["inv"]].astype(float),
                         (8,B.QUERY_N,16)))for layout,tab in rows.items()}

def choose(values,action):
    a,b=[values[k]for k in B.PLANS]
    return {k:np.where(action[:,:,None]==0,a[k],b[k])for k in a}
