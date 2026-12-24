"""Fresh paired generator. Reuses the H19 wave kernel and H24 thermal law.

Four signs and scales per start. A model receives only one history.
The labels describe a complete strip so that inter-depth phase and
residual response are both measurable. CUDA batches are shardable.
"""
from pathlib import Path
import sys,time
import numpy as np
import torch
from scipy.fft import rfft2
from transfer24 import plates, volume
from observatory.h19 import wave
from .lattice import sites


def bump(nx,nz,rng):
    # Exact compact support in 20-cell physical coordinates. Apply
    # the odd-extension transform after building the source at nodes.
    i = rng.uniform(8.1,11.9)
    j = rng.uniform(3.65,4.05)
    if rng.random()<.5:
        j = 20.-j
    x = (np.arange(nx)+.5)*20./nx
    z = np.arange(nz//2+1)*40./nz
    def make(center,w,h):
        a = ((x[:,None]-i)/w)**2+((z[None]-center)/h)**2
        y = np.maximum(1.-a,0.)**2
        den = np.sqrt((y*y).sum())
        if den==0.:
            raise ValueError("unresolved input")
        # Equal integrated quadratic energy across grids and widths.
        amp = .09*np.sqrt(nx*nz/800.)
        return (y*amp/den).astype("f4")
    raw = np.array([make(j,2.35,.91),make(j,.98,.81),make(10.,1.35,1.25)])
    outside = (z<5.)|(z>15.)
    if np.any(raw[:2,:,(z>=5.)&(z<=15.)]) or np.any(raw[2,:,outside]):
        raise ValueError("intervention support")
    odd = np.concatenate([raw,-raw[:,:,1:-1][:,:,::-1]],2)
    return rfft2(odd),raw,np.array([i,j])


def wave_quartet(layer,n,b,seed,device):
    g=torch.Generator(device=device).manual_seed(seed)
    def rand(*tail):
        return torch.rand(b,*tail,generator=g,device=device)
    def integer(a,z):
        return torch.randint(a,z,(b,1,1),generator=g,device=device)
    t=(torch.arange(n,device=device)+.5)*20./n
    x=t[None,:,None]
    y=t[None,None,:]
    def source(i,j,s):
        return torch.exp(-.5*(((x-i)/s).square()+((y-j)/s).square()))
    margin=2. if layer else 3.25
    count=integer(2,6 if layer else 7)
    base=torch.zeros(b,n,n,device=device)
    locations=[]
    for k in range(6):
        a,h=(margin+(20-2*margin)*rand(2,1,1)).unbind(1)
        s=(.66+.88*rand(1,1)) if layer else (.38+1.15*rand(1,1))
        if layer:
            for _ in range(8):
                ok=torch.ones_like(a,dtype=torch.bool)
                for i,j,w in locations:
                    ok=ok&((a-i).square()+(h-j).square()>(1.28*(s+w)).square())
                u,v=(margin+(20-2*margin)*rand(2,1,1)).unbind(1)
                a,h=torch.where(ok,a,u),torch.where(ok,h,v)
            locations.append((a,h,s))
        base.add_((k<count)*source(a,h,s))
    if layer:
        size=integer(3,7)
        c=.40+.46*rand(6,1,1)
        speed=c[:,0].expand_as(base)
        freq=torch.arange(1,11,dtype=torch.float32,device=device)
        w=torch.sin(np.pi*.1*freq[:,None]*t)/freq[:,None]
        for j in range(1,6):
            f=rand(1,10)@w
            f=f/f.abs().amax(2,keepdim=True).clamp_min(1.e-5)
            frontier=(j+(rand(1,1)-.5)*.35+.28*f)*20/size
            speed=torch.where((x>frontier)&(j<size),c[:,j],speed)
        cut=18
        base=base/base.amax((1,2),keepdim=True)
    else:
        speed=.485+.32*rand(1,1)
        for i,j in ((5,5),(5,15),(15,5),(15,15)):
            a,h=(12.5*(rand(2,1,1)-.5)).unbind(1)
            speed=speed+(.27+.40*rand(1,1))*source(i+a,j+h,20*(1+rand(1,1))/12)
        cut=13
    # Cross slowness and wavelength. The sign of a local speed change
    # is independent of the broadband source and background law.
    i,j=(4.+12.*rand(2,1,1)).unbind(1)
    centers=source(i,j,1.45+1.4*rand(1,1))
    delta=(.06+.18*rand(1,1))*centers
    gain=torch.exp(delta[:,None]*torch.tensor([-1.,1.],device=device)[None,:,None,None])
    c=(speed[:,None]*gain).clamp(.26,1.84)
    speed=torch.stack([c,c],1).reshape(-1,n,n)
    # Perturb only the fine part, maintaining a common incident field.
    smooth=torch.nn.functional.avg_pool2d(base[:,None],n//10*2+1,1,n//10)[:,0]
    u=torch.stack([base,.70*base+.30*smooth],1)
    u=u[:,:,None].expand(-1,-1,2,-1,-1).reshape(-1,n,n).contiguous()
    return u,speed.contiguous(),cut


def area(n,device):
    return torch.from_numpy(plates.area(n).astype("f4")).to(device)


def pressure(seed,layer,n,b,device="cuda",check=False):
    u,c,cut=wave_quartet(layer,n,b,seed,device)
    wave.MAX_SPEED=1.85
    step,sub=wave.solver(u,c,1.,check)
    a=area(n,device)
    history=[]
    for k in range(cut+3):
        if k>=cut-12:
            history.append(a@u@a.T)
        if k<cut+2:
            for _ in range(sub):
                u=step()
    return torch.stack(history,1).reshape(b,4,15,20,20)


class Fluid:
    def __init__(self,seed,b,n,m,sub,device):
        self.device=device
        self.n,self.m=n,m
        z=volume.Volume(seed,b,n,m,sub)
        self.step=z.dt
        def tr(a):
            return torch.as_tensor(a,device=device)
        self.q=tr(z.state)
        self.coeff=tr(z.diss)
        self.vel=tr(z.vel)
        self.force=tr(z.force)
        self.x=tr(z.x)
        self.h=tr(z.h)
        self.trace=tr(z.trace.astype("f4"))
        self.lift=tr(z.lift.astype("f4"))
        self.mirror=tr(z.mirror)
        self.wx,self.wz,self.z=map(tr,(z.wx,z.wz,z.z))
        self.warm=b
        self.seed=seed

    def rhs(self,q):
        u,w,a,v=torch.fft.irfft2(torch.cat((q[:,:1]*self.vel,q),1)).unbind(1)
        flux=torch.fft.rfft2(torch.stack((u*a,u*v,w*a,w*v),1))
        return q.flip(1)*self.force-flux[:,:2]*self.x-flux[:,2:]*self.h

    def tick(self):
        dt=self.step
        u=self.q*self.coeff
        a=u+dt*self.rhs(u)
        v=.75*u+.25*(a+dt*self.rhs(a))
        q=((1./3.)*u+(2./3.)*(v+dt*self.rhs(v)))*self.coeff
        q=.5*(q-q.index_select(2,self.mirror).conj())
        v=q[:,0]
        for j in (0,1):
            v.sub_((v*self.trace[:,:,j]).sum(-1,keepdim=True)*self.lift[:,:,j])
        self.q.copy_(q)

    def frame(self):
        v=torch.fft.irfft2(self.q[:,1])
        t=.5*(v[:,:,:self.m//2]+v[:,:,1:self.m//2+1])+(1.-self.z)
        return self.wx@t@self.wz.T

    def excite(self):
        b=self.warm
        t=np.stack([bump(self.n,self.m,np.random.default_rng(self.seed+204721+9741*k))[0][:2]
                   for k in range(b)])
        pulse=torch.as_tensor(t,device=self.device)
        self.q=self.q.repeat_interleave(4,0)
        self.coeff=self.coeff.repeat_interleave(4,0)
        for k in (0,1):
            self.q[2*k::4,1]-=pulse[:,k]
            self.q[2*k+1::4,1]+=pulse[:,k]



def integrate(u,sub,count):
    # Capture once per physical state shape. Every tick is in place.
    if u.q.device.type!="cuda":
        for _ in range(count*sub):
            u.tick()
        return
    raise ValueError("use graph integrator")


def stepper(u,sub):
    if u.q.device.type!="cuda":
        return lambda:integrate(u,sub,1)
    # Warm cuFFT plans and restore state exactly. One graph covers
    # a divisor of a stored frame interval.
    save=u.q.clone()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    unit=4 if sub%4==0 else (3 if sub%3==0 else (2 if sub%2==0 else 1))
    with torch.cuda.stream(stream):
        for _ in range(4):
            u.tick()
    torch.cuda.current_stream().wait_stream(stream)
    u.q.copy_(save)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for _ in range(unit):
            u.tick()
    u.q.copy_(save)
    def advance():
        for _ in range(sub//unit):
            graph.replay()
    return advance


def thermal(seed,b,mesh,when,device="cuda"):
    nx,nz,sub=mesh
    sim=Fluid(seed,b,nx,nz,sub,device)
    advance=stepper(sim,sub)
    history=[]
    for s in range(when+11):
        if s:
            advance()
        if s<when-12:
            continue
        if s==when:
            sim.excite()
            advance=stepper(sim,sub)
        y=sim.frame()
        if s<when:
            y=y.repeat_interleave(4,0)
        history.append(y)
    buf=torch.stack(history,1)
    slip=torch.fft.irfft2(sim.q[:,:1]*sim.vel)[...,::nz//2].abs().max().item()
    if not slip<1.e-5 or not torch.isfinite(buf).all()or buf.abs().max()>5.:
        raise ArithmeticError(("thermal check",slip))
    return buf.reshape(b,4,23,20,20)


def test(device):
    mesh=(64,40,20)
    kb=839233
    h=Fluid(kb,2,*mesh,device)
    s=volume.Volume(kb,2,*mesh)
    for _ in range(4):
        h.tick()
        s.step()
    np.testing.assert_allclose(h.frame().cpu().numpy(),s.frame(),atol=1.2e-5,rtol=1.e-5)
    h.excite()
    np.testing.assert_allclose(h.frame()[0].cpu().numpy()+h.frame()[1].cpu().numpy(),
                               2.*s.frame()[0],atol=1.2e-5)
    for layer in (True,False):
        p,c,cut=wave_quartet(layer,80,6,973881,device)
        assert torch.isfinite(p).all()and c.shape==p.shape==(24,80,80)
        torch.testing.assert_close(p[0::4],p[1::4])
        torch.testing.assert_close(c[0::4],c[2::4])
        assert torch.all(c[0::4]<=c[1::4])
    print("quartets and thermal steps",device,"ok",flush=True)


def transport(v,grid):
    i,j,t=[torch.as_tensor(a,device=v.device)for a in grid.T]
    x=v[:,:,12+t,i,j]
    u=v[:,:,-5:,8:12,5:15]
    y=torch.diff(u,dim=2).reshape(len(v),4,160)
    return torch.cat([x,y],2).cpu().numpy()


def waves(job,batch,slot,i):
    layer=job=="strata"
    seed=238195807113+int(layer)*1500000+i*8+slot
    n=(100,120,140,160)[(slot//2+i)%4]
    return pressure(seed,layer,n,batch,check=(i==0)),seed,n


def plateset(batch,slot,i):
    seed=85477701084+i*101+slot*389807
    cfg=((80,48,24),(96,64,28),(120,80,36),(128,96,40))[(slot//2+i)%4]
    when=(16,22,25,29,34,38,46,52)[(i//4+slot)%8]
    v=thermal(seed,batch,cfg,when)
    return v,seed,(*cfg,when)


def emit(root,slot,k,i,b,grid):
    f=root/k/f"a{slot}_{i:04d}.npz"
    if f.exists():
        with np.load(f,allow_pickle=False) as a:
            if not (str(a["family"])==k and int(a["i"])==i and int(a["slot"])==slot
                  and np.array_equal(a["grid"],grid)and np.isfinite(a["rows"]).all()):
                raise ValueError("partial")
        return
    t=time.monotonic()
    if k=="plume":
        v,seed,config=plateset(b,slot,i)
        z=np.stack([transport(v[:,:,age:age+15],grid)for age in (3,7)],1)
    else:
        v,seed,config=waves(k,b,slot,i)
        z=transport(v,grid)[:,None]
    if (not np.isfinite(z).all()or np.abs(z).max()>=10 or
        np.abs(z[:,:,0,-160:]-z[:,:,1,-160:]).max()==0.):
        raise ArithmeticError("contrast")
    f.parent.mkdir(exist_ok=True,parents=True)
    temp=f.with_suffix(".pending.npz")
    np.savez(temp,rows=z,seed=seed,slot=slot,i=i,grid=grid,config=config,family=k,
             elapsed=time.monotonic()-t)
    temp.replace(f)
    if i<2 or i%4==3:
        print("made",slot,k,i,round(time.monotonic()-t,3),z.shape,round(float(z.std()),6),flush=True)


def generate(root,slot,count):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if slot not in range(8)or not torch.cuda.is_available():
        raise ValueError("required assigned GPU")
    print("start",slot,torch.cuda.get_device_name(),torch.__version__,flush=True)
    test("cuda")
    grid=sites()
    for i in range(count):
        # The two physical populations are independent within every
        # file across wave starts. Thermal starts share large scales,
        # so a file is always an indivisible statistical block.
        emit(root,slot,"strata",i,128,grid)
        emit(root,slot,"bumps",i,128,grid)
        emit(root,slot,"plume",i,40,grid)
    print("bank complete",slot,count,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="test":
        test("cpu")
    else:
        generate(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
