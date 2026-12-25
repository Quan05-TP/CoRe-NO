"""Cross a local speed intervention with a source bandwidth change."""
import torch
import numpy as np
from continuum25 import quartet as Q
from . import sources as S
from escape30 import curriculum


@torch.no_grad()
def simulate(dest,seed,layer,batches,batch=64,sides=(60,80,100,120),device="cuda"):
    torch.set_num_threads(1)
    with curriculum.exact():
        rows=[]
        meshes=[]
        for j in range(batches):
            n=sides[j%len(sides)]
            data=Q.pressure(seed+j,layer,n,batch,device,check=j==0)
            a=S.read_frames(data[:,:,-7:])
            assert float(a.abs().max())<15.
            rows.append(a.cpu().numpy())
            meshes.extend([n]*batch)
            if j%8==7 or j==0:print("sound",layer,j+1,batches,n,flush=True)
        S.store(dest,np.concatenate(rows,0),seed,side=np.asarray(meshes),layer=layer)
