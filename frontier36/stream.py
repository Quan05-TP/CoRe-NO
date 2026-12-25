"""Common source blocks and independent partitions for physics and decisions."""
from pathlib import Path
import torch
import numpy as np
from relay35 import source,regimes
from . import prepare as P,shear,risk,exchange


def train(folders,device="cuda"):
    a,b,c=regimes.make(*folders,device=device)
    with np.load(folders[0]/"ShearStudy.npz",allow_pickle=False)as h:
        w=torch.as_tensor(h["values"],device=device)
    with np.load(folders[0]/"LayeredStudy.npz",allow_pickle=False)as h:
        r=torch.as_tensor(h["values"],device=device)
    c=torch.cat([c,w,r])
    u=torch.Generator(device="cpu").manual_seed(360521)
    c=c.index_select(0,torch.randperm(len(c),generator=u).to(device))
    assert [len(v)for v in (a,b,c)]==[118784,135168,215040]
    assert all(v.shape[1:]==(4,235)and torch.isfinite(v).all()for v in (a,b,c))
    return [a,b,c]


def partition(folders,n=192,parts=3,extra=False):
    # A source is fitted on data disjoint from the decision table,
    # which is in turn disjoint from the factual outcome audit.
    # Every view, orientation and sampling cadence of a trajectory
    # inherits its owner's group. Split across runs, before selection.
    rows=list(source.synthetic(*folders,"Cal"))+list(regimes.tests(folders[0],"Cal"))
    rows.extend(shear.tests(folders[0],"Cal"))
    if extra:rows.extend(exchange.tests(folders[0],"Cal"))
    split=[[]for _ in range(parts)]
    for label,(x,y),g in rows:
        key=np.unique(g)
        # Cycle through ages in all three splits. A contiguous split
        # would confound age with role on the four CrossCal batches.
        for i in range(parts):
            ix=np.flatnonzero(np.isin(g,key[i::parts]))
            assert len(ix)>=n,(label,i,len(ix),n)
            split[i].append((label,(x[ix],y[ix]),g[ix]))
    return [source.select(batch,n)for batch in split]


def calibration(folders,device="cuda",n=192,extra=False):
    from itertools import combinations
    chunks=partition(folders,n,extra=extra)
    names,idx=chunks[0][:2]
    assert len(set(names))==len(names)==(56 if extra else 50)
    packed=[]
    for keys,labels,x,y,groups in chunks:
        assert keys==names and np.array_equal(idx,labels)
        assert x.shape==(len(names)*n,75)and y.shape==(len(x),160)
        packed.append((torch.tensor(x,device=device),torch.tensor(y,device=device)))
    for a,b in combinations(chunks,2):
        for i in range(len(names)):
            pick=idx==i
            assert not np.intersect1d(a[-1][pick],b[-1][pick]).size
    label=torch.tensor(idx,device=device,dtype=torch.long)
    return (*packed,label,names)


def memory(bank,device="cuda",m=8192):
    j=risk.geometry(device)[3]
    # Separate selection of complete training blocks. Do not use
    # any calibration labels to build this prior.
    pieces=[]
    for i,v in enumerate(bank):
        g=torch.Generator(device="cpu").manual_seed(360736+i)
        ix=torch.randperm(len(v),generator=g)[:m].to(device)
        pieces.append(v.index_select(0,ix).flatten(0,1))
    rows=torch.cat(pieces)
    return rows[:,:75].contiguous(),rows[:,75:].index_select(1,j).contiguous()


def example(rows,device):
    q=[t[:rows].flatten(0,1)for t in source.make(None,None,None,None,device,True)]
    v=torch.cat(q)
    # Keep enough examples per conditional law.
    keys=torch.arange(3,device=device).repeat_interleave(rows*4)
    return (v[:,:75].contiguous(),v[:,75:].contiguous()),keys
