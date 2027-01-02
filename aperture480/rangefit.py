"""Estimate travel surfaces from paired training arrays only.

A ridge fit locates wavefronts in impulse-response maps. The surface is a
robust fit to squared delays, with optional offset refinement. Units are
sample indices and native image pixels. No scanner positions are required.
"""
from pathlib import Path
import os,sys,json,time,math
import numpy as np
import torch
from torch.nn import functional as F

def grid(m=256):
    u=(torch.arange(m,device='cuda',dtype=torch.double)+.5)*(256./m)-128.
    return [v.flatten()/128. for v in torch.meshgrid(u,u,indexing='ij')]

def infer(x,s,m=96):
    # Dual or primal ridge, whichever system is smaller.
    z=F.interpolate(x[:,None],(m,m),mode='area')[:,0].flatten(1)
    z=(z-z.mean(0)).double()
    if len(z)<z.shape[1]:
        g=z@z.T
        g.diagonal().add_(.13*g.diagonal().mean())
        f=torch.cholesky_solve(z,torch.linalg.cholesky(g)).T
    else:
        g=z.T@z
        g.diagonal().add_(.13*g.diagonal().mean())
        f=torch.cholesky_solve(z.T,torch.linalg.cholesky(g))
    f=f.float()
    with torch.no_grad():
        for i in range(s.size(1)):
            a=s[:,i].contiguous()
            a=a-a.mean(0)
            pulse=f@a
            energy=F.avg_pool1d(pulse.square()[:,None],11,stride=1,padding=5)[:,0]
            peak,t=energy[:,20:-20].max(1)
            strength=peak/energy.mean(1).clamp_min(1.e-14)
            yield (t+20).double(),strength.double()

def fit(d,w,m=96):
    a,b=grid(m)
    basis=torch.stack((a*0+1,a,b,a*a+b*b),dim=1)
    scale=w.clamp(0,90).pow(1.5)
    weight=scale
    for j in range(17):
        Q=basis.T*weight
        p=torch.linalg.solve(Q@basis,Q@d.square())
        t=(basis@p).clamp_min(1.).sqrt()
        err=d-t
        weight=scale/(1.+(err/max(3.,70.*.71**j)).square())
    error0=err.abs().median()
    # Offset relative to arbitrary time zero, and two receiver coordinates
    # in units of half the field of view.
    u=-p[1:3]/(2*p[3].clamp_min(1.))
    r=torch.cat([u,p[3:4].clamp_min(1.).sqrt(),p[:1]*0.])
    if p[3]>0 and float(u.norm())<10.:
        for j in range(32):
            v=((a-r[0])**2+(b-r[1])**2).clamp_min(1.e-9).sqrt()
            err=d-(r[2]*v+r[3])
            J=torch.stack([r[2]*(r[0]-a)/v,r[2]*(r[1]-b)/v,v,a*0+1.],1)
            wt=scale/(1.+(err/max(3.,100.*.74**j)).square())
            B=J.T*wt
            step=torch.linalg.solve(B@J,B@err)
            r=r+.75*step
    err1=d-(((a-r[0])**2+(b-r[1])**2).sqrt()*r[2]+r[3])
    summary=[error0,err1.abs().median(),(err1.abs()<5.).double().mean(),w.median()]
    return torch.cat([p,r,torch.stack(summary)])

def extract(path,kind,n):
    return torch.from_numpy(np.array(np.load(path/(kind+'.npy'),mmap_mode='r')[:n])).cuda()

def run(path,out,ch,n,m):
    t=time.monotonic()
    torch.backends.cuda.matmul.allow_tf32=False
    X=extract(path,'pressure',n)
    Y=extract(path,'signal',n)[:,ch].contiguous()
    assert len(X)==len(Y)==n
    power=torch.fft.rfft(Y).abs().square().mean((0,1))
    s=torch.searchsorted(power.cumsum(0)/power.sum(),power.new_tensor([.01,.1,.5,.9,.95,.99,.999]))
    print('spectrum',s.cpu().tolist(),int(power.argmax()),flush=True)
    coeff=[]
    for j,(d,w) in enumerate(infer(X,Y,m)):
        p=fit(d,w,m).cpu().numpy()
        print('channel',ch[j],np.round(p[4:],3).tolist(),flush=True)
        coeff.append(p)
    summary=np.stack(coeff)
    print('median',np.round(np.median(summary[:,4:],0),3).tolist(),round(time.monotonic()-t,2),flush=True)
    with out.open('xb')as f:np.savez(f,columns=ch,coeff=summary,n=n,m=m)

if __name__=='__main__':
    folder,slot=Path(sys.argv[1]),int(sys.argv[2])
    parent=folder.parent
    task='sv' if slot<4 else 'sm'
    source=parent/'preview'/task
    for j in range(240):
        if all((source/(s+'.npy')).exists()for s in ('signal','pressure')):break
        time.sleep(1)
    if (source/'signal.npy').exists() and (source/'pressure.npy').exists():
        run(source,folder/f'fit{slot}.npz',list(range((slot%4)*8,(slot%4+1)*8)),2304,96)
    else:print('partial read unavailable',task,flush=True)
