"""Migration features for leave-one-medium-out learning. No access to the query medium's labels."""
from pathlib import Path
import sys,time,math
import torch
from torch.nn import functional as F
import numpy as np
from . import arrival356 as A
from . import project349 as W
from .linear348 import load,warm,resize,reduce,expand,right
from .registry import ar,save,table
from .mesh303 import tick
from .report69 import archive
LOCK="ae2ce1b0a8cd5fb5ce12ea2711a6dfc01a712e57a537617d36bdf49ffc7d8790"
ROOT="migration357a"
def table_for(home,held):
    path=home/A.ROOT
    assert ar.stamp(path/"sealed.json")==LOCK
    filt=ar.get(path/"sealed.json")["tables"]
    arr=[]
    for m in A.source_pair(held):
        p=path/f"table{m}.npz"
        assert m!=held and ar.stamp(p)==filt[m]["sha"]
        with np.load(p,allow_pickle=False)as z:arr.append(torch.from_numpy(z["data"]).cuda())
    return torch.stack(arr)

def time_maps(arr):
    # Physical sensor ordering is known. The two inferred arrival tables come from the
    # source domains only. Include the straight-ray limit, never use the held map.
    z=arr[:,0]
    c=arr[:,1]
    base=(z.mean(0)+c.mean(0))*.5
    return base,z,c

def prepare(x,arr):
    n=len(x)
    v=A.raw(x)
    signal=A.features(v)
    base,z,c=time_maps(arr)
    sc,score=A.register(signal,base)
    sc=sc.clamp(.78,1.24)
    t=(base[None]+.4)*sc[:,None,None]-.4
    gen=torch.Generator().manual_seed(65143)
    perm=torch.randperm(128,generator=gen)
    fixed=base[None].expand(n,-1,-1)
    # Different views have identical dimensions. Preserve signed and quadrature waves.
    tensors=[A.migrate(signal,r) for r in (fixed,t,t[:,:,perm])]
    # Comparison with migration under each admissible operator, no test map.
    lenses=[A.migrate(signal,d[None].expand(n,-1,-1))for d in z]
    analytic=torch.stack((v,signal[:,1],signal[:,2],signal[:,4]),1).transpose(2,3)
    unwrapped=F.pixel_unshuffle(analytic.contiguous(),2)
    gains=torch.stack([sc,score.mean(1),score.std(1)],1)
    # Keep first 4 statistics for fixed and adaptive, first 2 for source-specific and scrambling.
    return dict(raw=unwrapped,stat=tensors[0][:,:32],adjust=tensors[1][:,:32],
                null=tensors[2][:,:16],ref=torch.cat([d[:,:16]for d in lenses],1),gain=gains)

def process(root,home,held,m,s):
    assert m in A.source_pair(held)and s in ("train","dev")
    arr=table_for(home,held)
    x=load(home,m,s,"x")
    # One set of 9,000 labelled examples per medium. No held pressure or target in the fit.
    blocks=[]
    start=tick()
    for lo in range(0,len(x),500):
        t=tick()
        features=[prepare(z,arr)for z in x[lo:lo+500].split(16)]
        raw={k:torch.cat([g[k]for g in features],0).half()for k in features[0]}
        elapsed=tick()-t
        output=f"hold{held}_{m}_{s}_{lo}.npz"
        digest=save(root/output,**{k:v.cpu().numpy()for k,v in raw.items()})
        blocks.append(dict(held=held,m=m,s=s,start=lo,n=len(raw["gain"]),path=output,sha=digest,
                           seconds=elapsed,bytes=(root/output).stat().st_size))
        if lo%3000==0:print("made",held,m,s,lo,round(tick()-start,1),flush=True)
    return blocks
def summary(root,home):
    allrows=[q for i in range(8)for q in ar.get(root/f"slot{i}.json")["rows"]]
    assert len(set(v["path"]for v in allrows))==len(allrows)==114
    assert all(q["held"]!=q["m"]and (root/q["path"]).stat().st_size==q["bytes"]for q in allrows)
    assert sum(q["n"]for q in allrows)==57000
    table(root/"ledger.csv",allrows)
    ar.put(root/"sealed.json",dict(input=LOCK,ledger=ar.stamp(root/"ledger.csv")))
    print("locked",ar.stamp(root/"sealed.json"),sum(v["seconds"]for v in allrows),sum(v["bytes"]for v in allrows))
    archive(home,root,["ledger.csv","sealed.json"],"pack357_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:
        t=warm()
        i=int(job)
        roles=[(h,m)for h in range(3)for m in A.source_pair(h)]
        tasks=[(*roles[i],"train")]if i<6 else [(*roles[j],"dev")for j in range(i-6,6,2)]
        rows=[v for h,m,s in tasks for v in process(root,home,h,m,s)]
        ar.put(root/f"slot{i}.json",dict(rows=rows))
        print("end",i,tick()-t,flush=True)
