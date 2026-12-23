"""Indistinguishable temperature histories caused by unobserved velocity.

Two finite-amplitude Boussinesq solves use reciprocal initial velocities,
identical known material, initial temperature, and boundary temperatures.
The linearization chooses a velocity direction. All empirical ambiguity
measures use the nonlinear, independently replayed motions.
"""
import math,time,sys,json
from pathlib import Path
import numpy as np
import torch
from . import crossheat as H,crosswave as C,bank as B

def potentials(n=12,h=10):
    return [(i,j,k)for i in range(1,n+1) for k in (0,1)for j in range(1,h+1)]

def configuration(batch,nx,nz,dt,ra,pr,filter_strength):
    par=np.tile([[np.log10(ra),pr,.5,.1,0.]],(batch,1))
    box=H.prepare(par,nx,nz,dt,filter_strength)
    # Derive double precision frequencies and damping. The paired
    # subtraction of weak temperature signals is sensitive to precision.
    i=torch.fft.fftfreq(nx,1/nx,dtype=torch.float64)[:,None]
    j=torch.fft.rfftfreq(nz,1/nz,dtype=torch.float64)[None,:]
    k=i*(.5*math.pi)
    l=j*math.pi
    d=k.square()+l.square()
    cut=(i.abs()<nx/3)&(j>0)&(j<nz/3)
    box.dx=(1j*k*cut)[None]
    box.dz=(1j*l*cut)[None]
    box.v=torch.stack((box.dz[0],-box.dx[0]),0)/d.clamp_min(1.e-5)
    box.force=torch.stack((box.dx[0],box.v[1]),0)
    kappa=1./math.sqrt(ra*pr)
    diss=torch.tensor([pr*kappa,kappa],dtype=torch.float64)[:,None,None]*d
    high=((i*3/nx)**2+(j*3/nz)**2)**4
    box.half=torch.exp(-dt*.5*(diss+filter_strength*high))*cut
    basis=torch.stack([box.dz[0].imag*(j%2==k)for k in (0,1)],-1)
    box.trace=(basis!=0)*box.v[0].imag[...,None]
    box.lift=basis/(basis*box.trace).sum(1,keepdim=True).clamp_min(1.e-9)
    box.S=box.S.to(torch.complex128)
    for key in ("drive","wx","wz","z"):setattr(box,key,getattr(box,key).double())
    box.state=box.state.to(torch.complex128)
    return box

def basis(box,columns):
    # psi = e_i(x) sin^2(pi z) sin(j pi z). Both velocity components
    # vanish at either plate. No directional singularity or zero mode.
    ix,jz,phase=torch.tensor(columns,dtype=torch.float64).T[:,:,None]
    nz=box.n
    nx=box.nx
    p=math.pi*torch.arange(nz,dtype=torch.float64)*2/nz
    q=2*math.pi*torch.arange(nx,dtype=torch.float64)/nx
    if int(ix.max())>=nx/3 or int(jz.max())+2>=nz/3:raise ValueError("unresolved basis")
    x=torch.cos(ix*q+phase*(math.pi/2))
    z=p.sin().square()*(jz*p).sin()
    psi=torch.fft.rfft2(x[:,:,None]*z[:,None])
    lap=box.dx.abs().square()+box.dz.abs().square()
    omega=psi*lap
    v=torch.fft.irfft2(omega[:,None]*box.v)
    rms=v.square().sum(1).mean((1,2)).sqrt()
    return box.enforce(torch.stack((omega/rms[:,None,None],omega*0.),1))

def tangent(box,q):
    # Exact derivative of the discrete SSP step at the conductive state.
    a=q*box.half
    f=lambda u:u.flip(1)*box.force
    b=a+box.dt*f(a)
    c=.75*a+.25*(b+box.dt*f(b))
    u=((1./3)*a+(2./3)*(c+box.dt*f(c)))*box.half
    return box.enforce(.5*(u-u.index_select(-2,box.mirror).conj()))

def replay(box,q,s,linear=False):
    fields=[box.frame(q)]
    for k in range(14):
        for _ in range(s):
            q=tangent(box,q)if linear else box.step(q)
        fields.append(box.frame(q))
    box.state=q
    w=box.wall_error()
    if not np.isfinite(w)or w>1.e-8:raise ValueError("wall")
    return torch.stack(fields,1).numpy()

def directions(nx,nz,s,dt,ra,pr,filter_strength,cols):
    X=[]
    for lo in range(0,len(cols),32):
        c=cols[lo:lo+32]
        b=configuration(len(c),nx,nz,dt,ra,pr,filter_strength)
        q=basis(b,c)
        h=replay(b,q,s,True)-b.frame(torch.zeros_like(q)).numpy()[:,None]
        X.append(C.project(h)[0])
    G=np.concatenate(X)
    _,sig,Q=np.linalg.svd(G[:,:124].T,full_matrices=True)
    V=Q[(sig>sig[0]*np.finfo(float).eps*max(G.shape)).sum():].T
    y=G[:,124:].T@V/4.
    _,sigma,x=np.linalg.svd(y,full_matrices=False)
    w=V@x[0]
    return w,dict(singular=float(sigma[0]),fraction=float(sigma[0]/np.linalg.norm(G[:,124:]/4.,2)),
          residual=float(abs(w@G[:,:124]).max()),kernel=int(V.shape[1]))

def initial(box,cols,weights):
    q=0.
    for j in range(0,len(cols),32):
        base=basis(box,cols[j:j+32])
        w=torch.from_numpy(weights[j:j+32])
        q=q+(base*w[:,None,None,None]).sum(0)
    v=torch.fft.irfft2(q[:1]*box.v)
    return q,float(v.square().sum(0).mean().sqrt())

def compare(p,r):
    a,b=p[:124],r[:124]
    u,v=p[124:],r[124:]
    m=float(B.rms((a+b)*.5))
    t=float(.5*(B.rms(u)+B.rms(v)))
    h=float(.5*B.rms(u-v))
    return dict(signal=m,center=t,lower=h,relative=h/max(m,1.e-25),hold=h/max(t,1.e-25),
         noise=float(.5*np.max(np.abs(a-b))/max(m,1.e-25)),
         corr=float(np.mean(u*v)/max(1.e-24,B.rms(u)*B.rms(v))))

def trial(nx,nz,s,dt,ra,pr,filter_strength,cols,weights,amp,unit):
    box=configuration(2*len(amp),nx,nz,dt,ra,pr,filter_strength)
    q,size=initial(box,cols,weights)
    if unit is None:unit=size
    coeff=np.asarray(amp,dtype=float)[:,None]*np.array([[1.,-1.]])/unit
    init=q[None]*torch.from_numpy(coeff.ravel())[:,None,None,None]
    if init[:,1].abs().max()>0:raise ValueError("temperature")
    fields=replay(box,init,s)
    if (np.max(np.abs(fields))>3. or not np.isfinite(fields).all()):raise ValueError("trajectory")
    x,d=C.project(fields)
    out={}
    level=box.frame(torch.zeros_like(init)).numpy()
    for i,a in enumerate(amp):
        p=x[2*i]
        r=x[2*i+1]
        g=compare(p,r)
        diff=C.project(fields[2*i:2*i+2]-level[2*i:2*i+2,None])[0][:,:124]
        radius=abs(p[:124]-r[:124]).max()*.5
        g.update(max_error=float(radius),motion=float(B.rms(diff.ravel())),
                 velocity=float(size*a/unit),wall=box.wall_error())
        out[str(a)]=g
    return out,unit

def run(path,count=4):
    torch.set_num_threads(1)
    samples=[(1.e5,1.,.2),(1.e5,10.,.5),(2.e6,1.,.2),(2500.,.7,.5)]
    tic=time.perf_counter()
    results=[]
    for ra,pr,gap in samples[:count]:
        s=int(round(gap/.025))
        cols=potentials()
        params=(48,48,s,.025,ra,pr,.05)
        w,doc=directions(*params,cols)
        print(ra,pr,"tangent",doc,flush=True)
        steps=[]
        ref=None
        for n,f in [(48,1),(48,2),(72,2),(96,4)]:
            ans,ref=trial(n,n,s*f,.025/f,ra,pr,.05,cols,w,[.001,.003,.01,.03,.075],ref)
            steps.append(dict(n=n,refine=f,tests=ans))
            print(n,f,"max error, min risk, floor / hold",*(np.round([
                t["max_error"],t["lower"],t["hold"]],7)for t in ans.values()),
                "s",round(time.perf_counter()-tic,1),flush=True)
        results.append(dict(ra=ra,pr=pr,gap=gap,source=w.tolist(),tangent=doc,steps=steps))
    with path.open("x",encoding="utf8")as f:json.dump(results,f,allow_nan=False,indent=1)

if __name__=="__main__":run(Path(sys.argv[1]),*map(int,sys.argv[2:]))
