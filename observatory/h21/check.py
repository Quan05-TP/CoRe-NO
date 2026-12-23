"""Exercise the common loss on actual simulation rows, no public evaluation data."""
from pathlib import Path
import sys
import numpy as np
import torch
from . import matches as B
from ..h20 import stream as S

def smoke(root,device):
    torch.manual_seed(99139)
    for k in B.MODES:
        d=B.data(root,k,device)
        for arm in B.NEURAL:
            m=B.build(arm,k,d).to(device)
            q,f,n=B.tasks(arm,d,48)
            x,y=[torch.cat(u)for u in zip(*[(x[:4],y[:4])for x,y in q])]
            z,g=B.F.norm(x)
            val=f(m,z,y/g)if f else B.F.op.objective(m(z),y/g)
            val.backward()
            if not torch.isfinite(val)or not all(torch.isfinite(p.grad).all()for p in m.parameters()if p.grad is not None):
                raise ValueError(arm)
            m.eval()
            a=B.forecast(m,x)
            if a.shape!=(48,16):raise ValueError(arm)
            if B.native(arm):
                t,v=m.expand(z)
                if not torch.equal(t[:,S.IDS[k]],z)or not (v.sum(1)==75).all():raise ValueError(k)
                b=m.net(torch.where(v,t,torch.nan),v)*g
                torch.testing.assert_close(a,b,rtol=2.e-5,atol=2.e-6)
            if arm in B.ALIGNED:
                h,s=m.encode(z)
                y=m.read(h,s,m.rank)
                torch.testing.assert_close(a,y[:,0,m.central]*g,rtol=1.e-4,atol=2.e-6)
            del m,q,f
        print(k,device,len(B.NEURAL),"forwards and backwards",flush=True)
    return True

if __name__=="__main__":
    torch.set_num_threads(1)
    smoke(Path(sys.argv[1]),sys.argv[2])
