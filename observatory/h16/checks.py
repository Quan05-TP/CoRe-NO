"""Manufactured solutions for two synthetic source components."""
from pathlib import Path
import math,sys
import numpy as np,torch
from observatory.h15 import riemann
from observatory.h15.ranges import write
from . import heated

def heat_check(nx=96,nz=64,steps=250,dt=.02):
    # Horizontally invariant test, no flow and equal unit bottom offsets.
    box=heated.Domain(1,nx,nz,57471,device="cpu",dt=dt,filter_strength=0.)
    q=box.state.clone()
    diffusivity=.004
    l=torch.fft.rfftfreq(nz,1./nz)[None,:]*math.pi
    box.half[:]=torch.exp(-dt*.5*diffusivity*l*l)*(box.dz!=0)
    box.drive.fill_(1.)
    box.S=-nz*diffusivity*torch.fft.fft(box.drive)[:,:,None]*box.dz
    for _ in range(steps):q=box.step(q)
    t=steps*dt
    amp=(-2./(nz*nx)*q[0,1,0,1:9].imag).double()
    k=torch.arange(1,9,dtype=torch.float64)*math.pi
    target=2./k*(1.-torch.exp(-diffusivity*k*k*t))
    err=float((amp-target).abs().max())
    if err>1.e-5 or q[0,0].abs().max()>1.e-6:raise ValueError("vertical solution")
    return dict(nz=nz,t=t,absolute_error=err,amplitudes=amp.tolist(),exact=target.tolist())

def wave_check(n=100,average=True):
    # Exact homogeneous oblique wave before the boundary of the grid can
    # affect the center. The limiter examines points up to two cells away.
    def mesh():
        x=(torch.arange(n,dtype=torch.float64)+.5)*2/n
        k=math.pi*torch.tensor([3.,4.],dtype=torch.float64)
        return x[:,None]*k[0]+x[None,:]*k[1],k/k.norm(),float(k.norm())
    dt=.38
    tmax=12*(n//100)
    a,k,w=mesh()
    p=torch.cos(a)[None]
    # rho=4, K=4, c=1, impedance=4.
    u=p*(k[0]/4.)
    v=p*(k[1]/4.)
    imp=torch.full_like(p,4.)
    def split(p,u,v,flip):
        if flip:
            q,b=riemann.reference(p,v,imp,2,dt)
            z,a=riemann.reference(q,u,imp,1,dt)
        else:
            q,a=riemann.reference(p,u,imp,1,dt)
            z,b=riemann.reference(q,v,imp,2,dt)
        return z,a,b
    for i in range(tmax):
        if average:
            p,u,v=tuple(.5*(a+b)for a,b in zip(split(p,u,v,False),split(p,u,v,True)))
        else:
            p,u,v=split(p,u,v,i%2)
    exact=a-w*tmax*2*dt/n
    d=2*tmax+1
    view=exact[d:-d,d:-d]
    obs=p[0,d:-d,d:-d]
    coef=torch.linalg.lstsq(torch.column_stack([view.cos().flatten(),view.sin().flatten()]),
                             obs.flatten()).solution
    angle=float(torch.atan2(coef[1],coef[0]))
    err=float(torch.linalg.norm(obs-view.cos())/torch.linalg.norm(view.cos()))
    if err>.05:raise ValueError((n,err))
    return dict(n=n,steps=tmax,average=average,phase_degrees=angle*180/math.pi,
            amplitude=float(coef.norm()),relative_error=err)

def run():
    torch.set_num_threads(1)
    a=[heat_check(),heat_check(nz=96)]
    b=[wave_check(n,average)for n in (100,200,300)for average in (False,True)]
    for i in range(2):
        if b[i]["relative_error"]<=b[4+i]["relative_error"]:raise ValueError("refinement")
    return dict(heat=a,wave=b)

if __name__=="__main__":
    values=run()
    if len(sys.argv)>1:write(Path(sys.argv[1]),values)
    for r in values["wave"]:print(r)
    for r in values["heat"]:print(r["absolute_error"])
