"""Add dense, disjoint simulation sources across clocks and spatial frequencies.

Every train or evaluation row has its own scale. No pooled query context.
"""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from . import bank as B,screen as S

ORIGINAL=(6,7,8,9,10,11)

def addition(root,mode,key,old=ORIGINAL,n=3072):
    parts=B.rows(root,key)
    labels=B.labels(root,parts) if key=="fit"else None
    items=[]
    for i in old:
        v=parts[i]
        if labels is not None:
            # Keep both time origins together when subsampling a fold.
            m=min(len(v),n)if n else len(v)
            pos=(np.linspace(0,len(v)//2-1,m//2,dtype=int)[:,None]*2+[0,1]).ravel()
            v=v[pos]
        x=B.select(v,mode)
        y=x[:,75:]
        if labels is not None:y=np.column_stack([y,labels[i-6][pos]])
        items.append((torch.from_numpy(x[:,:75].copy()).float(),torch.from_numpy(y.copy()).float()))
    return items

def dataset(path,root,mode,counts,key,prior=True):
    bank=[S.read(path,n,key,mode,c if key=="fit"else None)for n,c in zip(S.KINDS,counts)]
    if prior:
        # Two extra roll strata for fast and moderate changes. Exclude unpaired
        # labels from causal comparisons. Ordinary dense learning ignores grouping.
        bank=addition(root,mode,key,(7,11,10,9))+bank
    return bank

def run(path,root,out,mode,limit,steps,tags,seeds,b=96,h=112,k=24,depth=3):
    if len(limit)!=4:raise ValueError("counts")
    train,dev=[dataset(path,root,mode,limit,key)for key in ("fit","dev")]
    hist=S.history(root,mode)
    with out.open("x",encoding="utf8")as o:
        for i,seed in enumerate(seeds):
            for tag in tags[::(-1)**i]:
                rec=S.fit_one(train,dev,hist,mode,tag,seed,steps,b,h,k,depth,verbose=True)
                print(tag,seed,rec["choice"],round(float(rec["dev"]),2),
                      np.round(list(rec["score"].values()),2),np.round(rec["cross"],2),flush=True)
                o.write(json.dumps(rec,allow_nan=False)+"\n")
                o.flush()

if __name__=="__main__":
    torch.set_num_threads(1)
    nums=lambda s:list(map(int,s.split(",")))
    z=sys.argv
    run(*map(Path,z[1:4]),z[4],nums(z[5]),int(z[6]),z[7].split(","),nums(z[8]),*map(int,z[9:]))
