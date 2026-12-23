"""Sparse observations with extra simulation-only training supervision."""
from pathlib import Path
import sys
import torch
import numpy as np
from . import stream as S, fit
from ..h19 import local

def prepare(out,root):
    src=local.mini(root,S.PLANS[0],"cpu",replacement="pulse_regular")
    parts=[]
    v,n=fit.read(out,"fit","cpu")
    for i,(u,y) in enumerate(src["fit"]):
        q=v.split(n.tolist())[i]
        if not torch.equal(q[:,S.N:],y):raise ValueError("match")
        if i<6:continue
        f=src["aux"][i].numpy().reshape(-1,5,10,10)
        if not np.array_equal(q[:,S.N:].numpy(),f[:,-1,3:7,3:7].reshape(-1,16)):
            raise ValueError("endpoint")
        if not np.array_equal(f[::2,2:],f[1::2,1:4]):raise ValueError("adjacent")
        parts.append(f)
    np.save(out/"motion.npy",np.concatenate(parts))
    print(sum(map(len,parts)),len(v))

class Dense:
    uses_index=True
    def __init__(self,folder,criterion,device="cuda"):
        f=torch.as_tensor(np.load(folder/"motion.npy").reshape(-1,500),device=device)
        v,n=fit.read(folder,"fit",device)
        n0=sum(n[:6])
        if len(f)!=sum(n[6:]):raise ValueError("labels")
        self.field=torch.cat([torch.zeros((n0,500),device=device),f],0)
        self.criterion=criterion
    def __call__(self,m,w,q,ids):
        n=len(w)//2
        fields=self.field[ids[-n:]]
        return self.criterion(m,w,q,n,fields)
if __name__=="__main__":prepare(Path(sys.argv[1]),Path(sys.argv[2]))
