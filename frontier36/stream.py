"""Common source blocks and independent partitions for physics and decisions."""
from pathlib import Path
import torch
import numpy as np
from relay35 import source,regimes
from . import prepare as P,shear,risk


def train(folders,device="cuda"):
    a,b,c=regimes.make(*folders,device=device)
    with np.load(folders[0]/"ShearStudy.npz",allow_pickle=False)as h:
        w=torch.as_tensor(h["values"],device=device)
    c=torch.cat([c,w])
    u=torch.Generator(device="cpu").manual_seed(360521)
    c=c.index_select(0,torch.randperm(len(c),generator=u).to(device))
    assert [len(v)for v in (a,b,c)]==[118784,135168,190464]
    assert all(v.shape[1:]==(4,235)and torch.isfinite(v).all()for v in (a,b,c))
    return [a,b,c]


def split(folders,n=192,trust=False):
    # Reserve the left/right halves of each source condition for
    # distinct entire simulations. All width, age, orientation and
    # clock views of a simulation stay together. Sibling conditions
    # inherit their common start order. Never split by shuffled row.
    a=list(source.synthetic(*folders,"Cal"))+list(regimes.tests(folders[0],"Cal"))
    a.extend(shear.tests(folders[0],"Cal"))
    rows=[]
    for label,(x,y),g in a:
        key=np.unique(g)
        keep=np.isin(g,key[len(key)//2:]if trust else key[:len(key)//2])
        idx=np.flatnonzero(keep)
        assert len(idx)>=n
        rows.append((label,(x[idx],y[idx]),g[idx]))
    names,ix,x,y,groups=source.select(rows,n)
    assert len(set(names))==len(names)==50 and x.shape==(50*n,75)
    return names,ix,x,y,groups


def calibration(folders,device="cuda",n=192):
    a,b=split(folders,n),split(folders,n,True)
    names,idx,x,y,groups=a
    assert b[0]==names and np.array_equal(idx,b[1])
    # Shared conditioning families are listed as separate strata.
    for i in range(len(names)):
        mask=idx==i
        assert not np.intersect1d(groups[mask],b[-1][mask]).size
    train=(torch.tensor(x,device=device),torch.tensor(y,device=device))
    trust=(torch.tensor(b[2],device=device),torch.tensor(b[3],device=device))
    label=torch.tensor(idx,device=device,dtype=torch.long)
    return train,trust,label,names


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
