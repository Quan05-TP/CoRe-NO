"""Controlled-source intervention. All roles use disjoint simulated systems.

The layers share a numerical family with the controlled Rolls test. Claims
on that family are explicitly conditional on this prior, shared by every
reader. No public or test field files or parameter vectors enter generation.
"""
import sys,io
from pathlib import Path
import numpy as np
import torch
from . import archive as ar
from .budget import configure
from .disjoint_source import ROLES
from .aperture_source import sample,model,CORE,GAPS,WIDTH
from .simulation import Solver,roll
from .layer import Layer
from .evaluate import await_fit

FORM=("Wave","Baffle","Interface","Cloud","Buoyant","Wall")
TRAJ=64
WALL=64
REPEAT=40
BANDS=2
SIZE=256
SLOTS=8
ROWS=(TRAJ*5*BANDS+WALL)*REPEAT*3
SUBSTEPS=10


class Channel(Layer):
    """Vary initial spectrum, Rayleigh and Prandtl without a lookup table."""
    def __init__(self,b,seed,dev):
        self.seed=seed
        self.n=n=96
        self.cases=list(range(b))
        self.device=dev
        self.dt=.05/SUBSTEPS
        self.torch=lambda x:torch.as_tensor(x,device=dev,dtype=torch.float64)
        k=torch.fft.fftfreq(n,device=dev,dtype=torch.float64)*n
        l=torch.fft.rfftfreq(n,device=dev,dtype=torch.float64)*n
        self.mask=(k[:,None].abs()<n/3.-.25)&(l[None,:]<n/3.-.25)&(l[None,:]!=0.)
        self.ix=1j*torch.pi*k[:,None]
        self.iz=1j*torch.pi*l[None,:]
        k2=self.ix.abs().square()+self.iz.abs().square()
        self.inv=k2.clamp_min(1.).reciprocal()
        self.tail=torch.maximum(k[:,None].abs(),l[None,:])>=n*.27
        self.reverse=(-torch.arange(n,device=dev))%n
        self.peak=torch.zeros(b,dtype=torch.float64,device=dev)
        gen=torch.Generator(device=dev).manual_seed(seed)
        self.rand=lambda *shape:torch.rand(*shape,generator=gen,device=dev,dtype=torch.float64)
        self.randn=lambda *shape:torch.randn(*shape,generator=gen,device=dev,dtype=torch.float64)
        ra=(self.rand(b)*np.log(9.)+np.log(28000.)).exp()
        pr=(self.rand(b)*np.log(7.)+np.log(.58)).exp()
        self.diff=torch.stack([(pr/ra).sqrt(),(ra*pr).rsqrt()],1)[:,:,None,None]*k2
        self.stiffness=(self.diff*self.mask).amax((1,2,3))*self.dt
        assert self.stiffness.max()<2.78

    def initial(self):
        n=self.n
        b=len(self.cases)
        x=self.randn(b,n,n)
        band=(self.ix.abs().square()+self.iz.abs().square())**.5/torch.pi
        power=(1.+band.square()).pow(-.25-self.rand(b,1,1)*.75)
        bandlimit=(band<4.+self.rand(b,1,1)*8.)
        z=torch.fft.rfft2(torch.stack([0.*x,x],1))*((power*bandlimit)[:,None])
        z=self.project(z)
        v=torch.fft.irfft2(z[:,1]).square().mean((1,2)).sqrt()
        return z*((.006+.02*self.rand(b))/v)[:,None,None,None]


@torch.no_grad()
def wall(seed,device="cuda"):
    sim=Channel(WALL,seed,device)
    z=sim.initial()
    values=[]
    ticks=363
    for j in range(ticks):
        if j>=64:
            a,w,p=sim.diagnostics(z)
            values.append(a)
        if j+1<ticks:
            for _ in range(SUBSTEPS):z=sim.step(z)
    q=torch.stack(values,1)
    assert torch.isfinite(q).all() and (sim.peak*sim.dt*48).max()<1.
    assert q[:,:,:,0].sub(1.).abs().max()<1.e-8 and q[:,:,:,-1].abs().max()<1.e-8
    return q.float()


class Media(Solver):
    def wavefield(self,kind,stride):
        """Acoustic wave with variable pressure flux, reflective walls and loss."""
        assert kind in range(3)
        random=self.random
        den0=random(.7,1.2)
        den1=random(.42,2.9)
        speed0=random(.21,.34)
        speed1=random(.115,.345)
        n=self.n
        def ramp(axis):return (axis/self.side-.5)
        if kind==2:
            angle=random(-torch.pi,torch.pi)
            patch=(ramp(self.x)*angle.cos()+ramp(self.y)*angle.sin())>random(-.30,.30)
        else:
            patch=torch.zeros((n,self.side,self.side),device=self.device,dtype=torch.bool)
            for _ in range(12):patch|=self.ellipse()<random(2.,25.)
        wall=torch.zeros_like(patch)
        if kind==1:
            side=random(10.,33.)
            # Piecewise barriers with openings, plus unmeasured random roughness.
            ox,oy=random(0.,self.side),random(0.,self.side)
            x,y=self.x+ox,self.y+oy
            for a,b in ((x,y),(y,x)):
                bar=(a%side)<random(.9,4.1)
                i,j=(a/side).floor(),(b/side).floor()
                key=(13.51*i+17.792*j+random(-9.,9.)).sin()
                wall|=bar&(key<random(-.1,.56))
        den=torch.where(patch,den1,den0)*(1.+.09*self.colored(random(5.,30.))).clamp(.75,1.28)
        speed=torch.where(patch,speed1,speed0)
        K=den*speed.square()
        valid=~wall
        def face(d):
            return 2.*(valid&roll(valid,-1,d))/(den+roll(den,-1,d))
        ex,ey=face(-2),face(-1)
        def op(p):
            j=ex*(roll(p,-1,-2)-p)
            l=ey*(roll(p,-1,-1)-p)
            return K*(j-roll(j,1,-2)+l-roll(l,1,-1))
        field=torch.zeros_like(den)
        width=random(1.7,9.)
        for j in range(8):
            r=self.ellipse()/width
            field+=self.gaussian()*(1.-r.square()*random(0.,1.))*(-.5*r.square()).exp()*(j<1.+random(0.,7.))
        p=field*valid
        prev=p+.5*op(p)
        damping=random(.0,.003)
        viscosity=random(.025,.36)
        arr=[]
        for j in range(286+stride*8+1):
            if j>=286 and (j-286)%stride==0:arr.append(p)
            v=p-prev
            p,prev=p+(1.-damping)*v+op(p+viscosity*v),p
        out=torch.stack(arr,1)
        assert (out*wall[:,None]).abs().max()==0. and torch.isfinite(out).all() and out.abs().max()<80.
        return out


def extract(field,g,seed,layer=False):
    b,nt,h,w=field.shape
    n=b*REPEAT
    dev=field.device
    gen=torch.Generator(device=dev).manual_seed(seed)
    def draw(m):return torch.randint(m,(n,1),generator=gen,device=dev)
    points=torch.tensor(model(g)[0]+list(CORE),device=dev)
    idx=torch.arange(b,device=dev).repeat_interleave(REPEAT)[:,None,None]
    if layer:
        # Mirror in x and reverse the vertical axis on half the simulations.
        j=draw(h)
        k=draw(w-36)+18
        x=(j+(2*draw(2)-1)*points[:,0])%h
        y=k+(2*draw(2)-1)*points[:,1]
        assert y.min()>=0 and y.max()<w
        factor=(draw(25)+1)
        times=draw(nt-4*25)+factor*torch.arange(5,device=dev)
    else:
        pitch=torch.tensor([1,1,1,2,3,3,4,6],device=dev)[draw(8)]
        x=(draw(h)+pitch*points[:,0])%h
        y=(draw(w)+pitch*points[:,1])%w
        times=draw(nt-4)+torch.arange(5,device=dev)
    raw=field[idx,times[...,None],x[:,None],y[:,None]]
    inputs=raw[:,:,:-16].flatten(1)
    target=raw[:,4,-16:]-raw[:,3,-16:]
    # Purposely do not encode a physics label in the time unit.
    dt=(torch.rand((n,1),device=dev,generator=gen)*4.6-4.).exp()
    return sample(inputs,target,dt,g,seed+3,noise=bool(seed%2))


def seedof(stage,slot):
    assert stage in range(len(ROLES)) and slot in range(SLOTS)
    return 3800000000+stage*1000000+slot*100000


@torch.no_grad()
def generate(stage,slot,device="cuda"):
    base=seedof(stage,slot)
    rows=[]
    for t in range(BANDS*5+1):
        seed=base+200*t
        kind=t%5 if t<5*BANDS else 5
        if kind==5:field=wall(seed,device)
        else:
            env=Media(seed,TRAJ,SIZE,device)
            gap=(1,2,4,5,7,9,12,17)[(slot+4*(t//5))%8]
            if kind<3:field=env.wavefield(kind,gap)
            elif kind==3:field=env.tracer(gap,100,slot%3)
            else:field=env.active(gap,184)
            del env
        assert torch.isfinite(field).all()and field.abs().max()<90.
        for j,g in enumerate(GAPS):
            rows.append(extract(field,g,seed+20*j+10+(slot+stage+t)%2,kind==5))
        print("simulated",stage,slot,FORM[kind],t,flush=True)
        del field
    x=torch.cat(rows)
    assert x.shape==(ROWS,WIDTH)and torch.isfinite(x).all()
    return x


def verify(home,slot,stage):
    f=home/f"{ROLES[stage]}{slot}.npy"
    s=ar.get(f.with_suffix(".json"))
    assert s==dict(stage=stage,slot=slot,sha=ar.stamp(f),rows=ROWS,seed=seedof(stage,slot))
    return f


def run(home,slot,prior):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=9500)
    torch.cuda.set_per_process_memory_fraction(.65)
    for stage in range(4):
        f=home/f"{ROLES[stage]}{slot}.npy"
        if not f.with_suffix(".json").exists():
            a=generate(stage,slot)
            b=io.BytesIO()
            np.save(b,a.cpu().numpy(),allow_pickle=False)
            ar.write(f,b.getvalue())
            del a,b
            ar.put(f.with_suffix(".json"),dict(stage=stage,slot=slot,sha=ar.stamp(f),rows=ROWS,
                                              seed=seedof(stage,slot)))
        verify(home,slot,stage)
        print("ready",stage,slot,flush=True)
    print("end",slot,flush=True)


def bank(home,stage,device="cuda"):
    parts=[]
    for i in range(SLOTS):
        path=verify(home,i,stage)
        parts.append(torch.from_numpy(np.load(path,allow_pickle=False)).to(device))
    return torch.cat(parts)


if __name__=="__main__":
    a,b,c=sys.argv[1:]
    run(Path(a),int(b),Path(c))
