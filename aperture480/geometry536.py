"""Training-only comparison of sensor order and learned propagation geometry.

Inject random smooth circular fields in sensor-index or fitted directional
coordinates. These are diagnostic controls. They are not the seven scored
measurement shifts and no injection label enters the inverse.
"""
from pathlib import Path
import math,json,sys,time
import torch
import numpy as np
from closure import frame,solve
from phase import NT
from probe520 import data
from profile_calibration import precision_models
from reliability import transform
from profiles512 import disparity
from stage import sha,put
from effects import publish

def geometry(theta):
    # Distance between unit propagation directions. Remove the origin of
    # the receiver index and give all orderings the same angular kernel.
    x=torch.stack((theta.cos(),theta.sin()),1).double()
    dist=torch.cdist(x,x)
    # Adaptive local scale from the four nearest other receivers.
    h=dist.topk(5,largest=False).values[:,-1].clamp_min(.03)
    # Include a small uniform edge to avoid disconnection across apertures.
    w=(-(dist*dist)/(h[:,None]*h[None,:])).exp()+.00001
    L=torch.diag(w.sum(1))-w
    d,v=torch.linalg.eigh(L)
    assert d[0].abs()<1.e-6 and d[1]>1.e-10
    return v[:,:11].T.float(),v[:,1:11].T.float()

def nuisance(theta,seed,n):
    g=torch.Generator().manual_seed(seed)
    coef=torch.randn(n,2,6,generator=g)
    # Shared realizations of Fourier coefficients, but different coordinates.
    k=torch.arange(1,4)[:,None]
    phi=k*theta
    basis=torch.cat((phi.sin(),phi.cos()),0)
    q=coef@basis
    q=q-q.mean(-1,keepdim=True)
    q=q/q.square().mean((0,2),keepdim=True).sqrt()
    return 3.*q[:,0],.07*q[:,1]

def run(root,task):
    torch.set_num_threads(4)
    home=root.parent
    t0=time.monotonic()
    x=data(home,task,'train')
    assert len(x)==14000 and x.shape[2]==320
    ids=range(0,4)if task=='sv'else range(4,8)
    directions=torch.from_numpy(np.concatenate([np.load(home/'phase'/f'phase{i}.npz')['theta']for i in ids]))
    assert directions.shape==(32,3)
    angle=directions[:,0].float()
    order=torch.arange(32)*(-2*math.pi/32)
    q=torch.randperm(32,generator=torch.Generator().manual_seed(955119))
    # Undo rotation and match the sign convention for comparable injections.
    angle=angle-angle[0]
    frame0=frame(32,x.device)
    bases={'cosine':(frame0[:11],frame0[1:11]),'cycle':geometry(order),
           'fitted':geometry(angle),'permuted':geometry(angle[q])}
    for a,b in bases.values():
        assert (a@a.T-torch.eye(11)).abs().max()<.00001 and b.mean(1).abs().max()<.00001
    models=precision_models(x[:9500],strength=.0000002)
    y=x[-256:]
    rows=[]
    for family,theta in (('index',order),('direction',angle)):
        t,g=nuisance(theta,500193,len(y))
        z=transform(y,t,g)
        for name,basis in bases.items():
            dt,dg=basis
            projection=(t-(t@dt.T)@dt).square().mean().sqrt()
            pred=[solve(models,v,basis,(1.,1.),'gn',4) for v in z.split(32)]
            im,tt,gg=[torch.cat(v)for v in zip(*pred)]
            e=disparity(im,y)
            assert torch.isfinite(e).all()
            row=dict(task=task,family=family,basis=name,n=len(t),raw=float(disparity(z,y).mean()),
                     wave=float(e.mean()),delay=float((tt-t).square().mean().sqrt()),
                     gain=float((gg-g).square().mean().sqrt()),projection=float(projection))
            print('trial',task,family,name,round(row['wave'],6),round(row['delay'],5),
                  round(row['projection'],5),round(time.monotonic()-t0,1),flush=True)
            rows.append(row)
    dest=root/(task+'.csv')
    publish(dest,rows)
    put(root/(task+'.json'),dict(task=task,digest=sha(dest),time=time.monotonic()-t0))
    print('complete',task,flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
