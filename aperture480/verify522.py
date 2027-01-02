"""Unit tests of the contrast projection and all controls on the cluster."""
import torch
import numpy as np
from contrasts522 import components,cell,stats,solve,target_moment,image,Fusion,MODES
from fit522 import Pair
from assessment514 import summary

def check():
    torch.set_num_threads(4)
    torch.manual_seed(9173)
    x=torch.randn(4,3,32,32,dtype=torch.float64)*.07
    x[0]=0.
    x[1,1]=x[1,2]
    d=components(x)
    assert (d.sum(1)-x).abs().max()<1.e-10
    e=torch.randn(4,32,32,dtype=torch.float64)*.07
    target=target_moment(d,e)
    scale,g=stats(d)
    w=solve(g,target)
    a,b,c,l,m,n=g
    u=torch.stack((a,l,n,l,b,m,n,m,c),-1).reshape(*a.shape,3,3)
    reg=.08*u.diagonal(dim1=-2,dim2=-1)+1.e-6
    v=torch.linalg.solve(u+torch.diag_embed(reg),target.movedim(2,-1)[...,None])[...,0].movedim(-1,2)
    assert torch.allclose(w,v,atol=1.e-9)
    z=image(d,w)
    assert ((z-e).square().mean((1,2))<=e.square().mean((1,2))+1.e-9).all()
    print('solve',float((w-v).abs().max()),flush=True)
    x=Pair(torch.randn(2,20,256,256,dtype=torch.half)*.13,torch.rand(2,13))
    y=torch.rand(2,256,256)
    for mode in MODES:
        net=Fusion(mode,8,1)
        loss,err,risk=net.loss(x.float(),y)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        with torch.no_grad():
            out=net(x.float())
            rows=summary(out,y,x.x[:,2].float(),True)
        assert len(rows)==24 and all(torch.isfinite(v).all()for v in rows.values())
        print(mode,round(float(loss),6),round(float(err),6),len(rows),flush=True)
    print('ok',len(MODES),flush=True)
if __name__=='__main__':check()
