"""Diagnostic on the H173 data after scoring. Run only in an opened study."""
import h5py,numpy as np,torch
from . import bases171 as D
from pathlib import Path
from infer60.registry import ar
for p in D.PARTS:
 for i in range(3):
    with h5py.File(D.data.file(Path('.'),p,i),'r')as ff:
        x=torch.tensor(ff["trajectory"][:20,:,:,:,0],device="cuda").double()
    n=128
    k=torch.fft.fftfreq(n,d=1./(2.*np.pi),dtype=x.dtype,device=x.device)
    i0,j0=torch.meshgrid(k,k,indexing="ij")
    w=torch.fft.fft2(x)
    r2=(i0*i0+j0*j0)
    rad=r2.clamp_min(1.e-12)
    m=0.5*(x[:,1:]+x[:,:-1])
    v=0.5*(w[:,1:]+w[:,:-1])
    m0=lambda a:torch.fft.ifft2(v*a).real
    dx,dy=m0(1j*i0),m0(1j*j0)
    ff=r2/((2.*np.pi/128)**2)
    phi=torch.arange(n,device=x.device,dtype=x.dtype)[:,None]*2.*np.pi/128.
    base=phi+phi.T
    f1=base.sin().expand_as(m)
    f2=base.cos().expand_as(m)
    adv=m0(1j*j0/rad)*dx-m0(1j*i0/rad)*dy
    u=x[:,1:]-x[:,:-1]
    a=torch.stack([m0(-r2),m,m**2,m**3,torch.ones_like(m),dx,dy,dx*m,dy*m,adv,f1,f2],-1)
    A=a[:,:10:2].flatten(0,-2).contiguous()
    B=u[:,:10:2].flatten()
    co=torch.linalg.solve(A.T@A+1.e-10*torch.eye(A.size(-1),device=x.device),A.T@B)
    err=lambda y,z:round(float(y.norm()/z.norm()),5)
    unit=w[:,1].abs().square().sum(0)
    pct=lambda b:round(1.-float(unit[ff<=b*b+.01].sum()/unit.sum()),9)
    print(p,i,err(A@co-B,B),err(a[:,-2:]@co-u[:,-2:],u[:,-2:]),[round(float(y),6)for y in co],*[pct(b)for b in (2,3,4,5,6,7,9)])
