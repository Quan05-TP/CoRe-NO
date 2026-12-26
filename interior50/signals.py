"""Ten times as many training examples at the prior source proportions."""
import torch
from aperture47 import signals as H
from interval46 import simulate as S
from law49 import signals as L
TOTAL=2150400


@torch.no_grad()
def source(layout,device="cuda",reps=7,n=10240):
    grid=S.xyz_for(layout,device)
    rows=[]
    for i in range(reps):
        for j in range(30):
            seed=5004123+j*103+i
            if j<7:v=S.draw(grid,j,seed,n)
            elif j<15:v=H.ensemble(grid,j,seed,n)
            else:v=L.waves(grid,seed,n,(j-15)%10)
            rows.append(v)
    w=torch.cat(rows)
    assert w.shape==(30*reps*n,123)and torch.isfinite(w).all()
    return w
