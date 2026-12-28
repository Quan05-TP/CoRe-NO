"""Independent thermal archive. Batched double-precision Boussinesq solver.

The solver follows parity52/layer.py on the doubled two-periodic domain.
Retain total temperature at physical points, not the anomaly used by the
integrator. Algebra and checks in THERMAL.md. No target field enters fitting.
"""
from pathlib import Path
import sys,time
import torch
import numpy as np
from .catalogue import THERMAL
from .archive import put,get,sha,save_trajectory,saved,assemble,pack,load

ENDS=(200,300,400)
SCALES=(1,5,20)
TICKS=tuple(sorted({e-i*s for e in ENDS for s in SCALES for i in range(11)}|{0,5,20,100}))
REFINE=(2,42)


def parameters(index):
    ra,pr,rep=THERMAL[index]
    return ra,pr,537331+index*1009


def start(n,seed):
    # Same physical perturbation on coarse and fine meshes.
    r=np.random.default_rng(seed)
    x=2.*np.arange(n)[:,None]/n
    z=x.T
    temp=0.
    for k in range(1,9):
        for m in range(1,6):
            phase=r.uniform(-np.pi,np.pi)
            temp+=r.normal()*np.sin(np.pi*m*z)*np.cos(np.pi*k*x+phase)/(1.+k*k+m*m)**.65
    return temp*(.012/np.sqrt(np.mean(temp**2)))


class Layer:
    def __init__(self,n,cases,device="cuda"):
        assert n in (96,192)
        self.n=n
        self.device=device
        self.cases=cases
        self.dt=.05/(10*n//96)
        self.torch=lambda x:torch.as_tensor(x,device=device)
        f=np.fft.fftfreq(n)*n
        g=np.fft.rfftfreq(n)*n
        self.mask=self.torch((np.abs(f[:,None])<n/3-.25)&(g[None,:]<n/3-.25)&(g[None,:]!=0.))
        self.iz=self.torch(1j*np.pi*g[None,:])
        self.ix=self.torch(1j*np.pi*f[:,None])
        k2=(np.pi*f[:,None])**2+(np.pi*g[None,:])**2
        self.inv=self.torch(np.divide(1.,k2,out=np.zeros_like(k2),where=k2>0.))
        self.tail=self.torch(np.maximum(abs(f[:,None]),g[None,:])>=n*.27)
        self.reverse=self.torch((-np.arange(n))%n)
        self.peak=torch.zeros(len(cases),device=device,dtype=torch.float64)
        Ra,Pr,_=np.asarray([parameters(i)for i in cases]).T
        self.diff=self.torch(np.column_stack([np.sqrt(Pr/Ra),1./np.sqrt(Pr*Ra)])[:,:,None,None]*k2)
        # Largest absolute negative real diffusion eigenvalue of a retained mode.
        self.stiffness=(self.diff*self.mask).amax((1,2,3))*self.dt
        if not torch.all(self.stiffness<2.78):raise ArithmeticError("diffusion stability limit")

    def project(self,z):
        return self.mask*(z-z.index_select(2,self.reverse).conj())*.5

    def initial(self):
        a=np.stack([start(self.n,parameters(i)[2])for i in self.cases])
        x=self.torch(np.stack([np.zeros_like(a),a],axis=1))
        return self.project(torch.fft.rfft2(x))

    def rhs(self,z):
        w,t=z.unbind(1)
        psi=self.inv*w
        u,v,ox,oz,tx,tz=torch.fft.irfft2(torch.stack([
            self.iz*psi,-self.ix*psi,self.ix*w,self.iz*w,self.ix*t,self.iz*t],1)).unbind(1)
        maximum=(u.abs()+v.abs()).amax((1,2))
        self.peak.copy_(torch.maximum(self.peak,maximum))
        wo,to=torch.fft.rfft2(torch.stack([-u*ox-v*oz,v-u*tx-v*tz],1)).unbind(1)
        src=torch.stack([wo+self.ix*t,to],1)
        return self.mask*src-self.diff*z

    def step(self,z):
        h=self.dt
        a=self.rhs(z)
        b=self.rhs(z+.5*h*a)
        c=self.rhs(z+.5*h*b)
        d=self.rhs(z+h*c)
        return self.project(z+(h/6.)*(a+2.*b+2.*c+d))

    def diagnostics(self,z):
        n=self.n
        anomaly=torch.fft.irfft2(z[:,1])
        wall=anomaly[:,:,[0,n//2]].abs().amax((1,2))
        down=n//96
        w=anomaly[:,::down,:n//2+1:down]
        temp=w+1.-torch.arange(49,device=z.device,dtype=torch.float64)/48.
        power=z[:,1].abs().square()
        tail=(power*self.tail).sum((1,2))/power.sum((1,2))
        return temp,wall,tail


@torch.no_grad()
def simulate(n,cases,device="cuda",ticks=TICKS):
    sim=Layer(n,cases,device)
    z=sim.initial()
    history=[]
    for j in range(max(ticks)+1):
        if j in ticks:history.append(sim.diagnostics(z))
        if j<max(ticks):
            for _ in range(10*n//96):z=sim.step(z)
    fields,wall,tail=(torch.stack(x,1).cpu().numpy()for x in zip(*history))
    rows=[]
    for q,k in enumerate(cases):
        ra,pr,seed=parameters(k)
        courant=float(sim.peak[q]*sim.dt*n/2.)
        assert fields[q].shape==(len(ticks),96,49)
        if not (np.isfinite(fields[q]).all()and wall[q].max()<1.e-9 and
                np.isfinite(tail[q]).all() and courant<1.):
            raise ArithmeticError(("thermal diagnostics",k,n,courant))
        rows.append(dict(case=k,ra=ra,pr=pr,seed=seed,dt=sim.dt,size=n,
                         max_boundary=float(wall[q].max()),peak_cfl=courant,
                         diffusion=float(sim.stiffness[q]),max_tail=float(tail[q].max()),
                         digest=sha(fields[q].tobytes())))
    return fields,rows


def blocks(a):
    for h in SCALES:
        for t in ENDS:
            tick=[t-j*h for j in range(10,-1,-1)]
            yield a[[TICKS.index(m)for m in tick]],np.asarray(tick)/20.


def compare(a,b):
    def rms(z):return np.mean(z*z,axis=(-2,-1))**.5
    base=1.-np.arange(49)/48.
    err=rms(a-b)
    rel=err/np.maximum(rms(b-base),1.e-14)
    assert rel[0]<1.e-10 and np.isfinite(rel).all()
    increments=[]
    for (q,t),(u,_)in zip(blocks(a),blocks(b)):
        y=q[-1]-q[-2]
        v=u[-1]-u[-2]
        increments.append([float(t[-1]),float(t[-1]-t[-2]),float(rms(y-v)),float(rms(v))])
    return dict(profile=np.stack([np.asarray(TICKS)/20.,err,rel],1).tolist(),increments=increments)


def curate(folder,slot,count=8,device="cuda"):
    assert 0<=slot<count
    cases=[i for i in range(slot,len(THERMAL),count)]
    if all(saved(folder,"Layer",i)for i in cases):return
    start=time.monotonic()
    base,details=simulate(96,cases,device)
    check=[i for i in cases if i in REFINE]
    if check:
        fine,meta=simulate(192,check,device)
        for pos,k in enumerate(check):
            c=compare(base[cases.index(k)],fine[pos])
            put(folder/f"compare{k}.json",dict(fine=meta[pos],**c))
            pack(folder/"fields"/f"fine{k}.npz",temperature=fine[pos])
    for q,k in enumerate(cases):
        h=pack(folder/"fields"/f"base{k}.npz",temperature=base[q])
        save_trajectory(folder,"Layer",blocks(base[q]),k//2,k,dict(archive=h,**details[q]))
    print("thermal",slot,cases,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    folder=Path(sys.argv[1])
    if sys.argv[2]=="join":
        for k in REFINE:get(folder/f"compare{k}.json")
        print(assemble(folder,"Layer",len(THERMAL)))
    else:curate(folder,int(sys.argv[2]))
