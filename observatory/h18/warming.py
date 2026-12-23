"""Two additional priors on temporal and spatial scales.

Generate 2D plate runs with low effective diffusivity or near-onset
conduction, and random lower-wall forcing that moves on a different
clock from the saved intervals. No 3D training samples or query
boundary conditions. The logged parameters are never network features.
"""
import math
import torch
from ..h15 import rolls
from ..h16 import heated


class Slow(rolls.PlateBox):
    """New draw of Ra and Pr, plus random wall drag at weak driving."""
    def __init__(self,batch,n,seed,device="cuda",dt=.018,aspect=2*math.pi):
        super().__init__(batch,n,seed,device,dt,aspect)
        rng=torch.Generator(device=device).manual_seed(seed+3701)
        u=torch.rand((batch,3),generator=rng,device=device)
        lr=3.20+1.36*u[:,0]
        pr=10**(-.39+.55*u[:,1])
        drag=.003+.045*u[:,2]
        self.truth=torch.stack([lr,pr,drag],1)
        k,l=self.dx.imag[0],self.dz.imag[0]
        nu=10**(-lr*.5)
        co=torch.stack([pr.sqrt(),pr.rsqrt()],1)*nu[:,None]
        rate=3.*((k/((math.pi/aspect)*(n/3)))**2+(l/(n*math.pi/6))**2)**4
        total=co[:,:,None,None]*(k.square()+l.square())+rate
        total[:,0]+=drag[:,None,None]
        self.half=torch.exp(-.5*dt*total)*self.cut


class Forced(heated.Domain):
    """Plate at z=0 with a constant and a smooth oscillating load.

    Use two spatial bumps with different phases. During a macro step
    keep the wall fixed at the midpoint of its two microsteps.
    """
    def __init__(self,batch,n,seed,device="cuda",dt=.02):
        super().__init__(batch,3*n//2,n,seed,device,dt=dt,aspect=4.)
        rng=torch.Generator(device=device).manual_seed(seed+4567)
        r=torch.rand((batch,6),generator=rng,device=device)
        x=torch.arange(self.nx,device=device)/self.nx
        self.main=self.drive.clone()
        self.heat=self.S.clone()
        # Random independent bump, allowing a second propagation path.
        self.rate=.03+.91*r[:,0]
        self.amplitude=(.10+.60*r[:,1])*(r[:,2]>.25)
        self.phase=2*math.pi*r[:,3]
        cap=self.truth[:,-1]*self.amplitude
        self.extra=cap[:,None]*torch.exp(-.5*((x[None,:]-r[:,4:5])/(.043+.22*r[:,5:])).square())
        kappa=10**(-self.truth[:,0]/2.)*self.truth[:,1].rsqrt()
        a=torch.fft.fft(self.extra)
        self.second=(-n*kappa[:,None,None]*a[:,:,None])*self.dz
        self.clock=torch.zeros(1,device=device)
    def boundary(self,t):
        phase=torch.sin(self.phase+self.rate*t)
        self.drive.copy_(self.main+self.extra*phase[:,None])
        self.S.copy_(self.heat+self.second*phase[:,None,None])

    def advance(self):
        self.boundary(self.clock+self.dt)
        self.state.copy_(self.step(self.step(self.state)))
        self.clock.add_(2*self.dt)
        self.boundary(self.clock)
    def reset(self,other):
        for name in ("main","heat","extra","second","half","phase","rate"):
            getattr(self,name).copy_(getattr(other,name))
        self.clock.zero_()
        self.state.zero_()
        self.boundary(self.clock)

def schema(slot,i):
    # All 8 slots cover these branches in every batch index. Switch the
    # assignments in blocks of 8 batches to amortize graph compilation.
    return ("slow","forced","broad","broad")[(slot+i//8)%4]


def settings(slot,i):
    from .slices import config
    key=schema(slot,i)
    if key=="broad":
        return config(slot,i)
    batch=slot+5*i
    if key=="slow":
        interval=(.12,.20,.29,.38,.45,.5,.54,.66,.82,1.1,1.35,1.72)[(slot+7*i)%12]
        return 64,24,2*math.pi,1,24+(slot*7+i*11)%30,max(1,round(interval*24))
    return 80,30,4.,0,(2,2,2,2,3,4,6,8)[(batch+3*(i//4))%8],30+((slot*3+i)%5)-2

def model(key,n,steps,aspect,batch,seed,device="cuda"):
    if key=="forced":return Forced(batch,n,seed,device,dt=.5/steps)
    cls=Slow if key=="slow"else rolls.PlateBox
    return cls(batch,n,seed,device,dt=.5/steps,aspect=aspect)

def advance(box):
    if isinstance(box,Forced):box.advance()
    else:box.state.copy_(box.step(box.step(box.state)))
def reset(box,raw):
    if isinstance(box,Forced):box.reset(raw)
    else:
        box.state.copy_(raw.state)
        box.half.copy_(raw.half)
def frame(box,seed,half,device):
    from .slices import origin
    if isinstance(box,Forced):
        if half:raise ValueError("full forced period")
        return lambda:box.frame(box.state)
    return origin(box,seed,half,device)

def gen(box,seed,half,steps,warm,gap,step,device):
    from .slices import episode
    if isinstance(box,Forced):box.boundary(box.clock)
    return episode(step,frame(box,seed,half,device),steps*warm,gap)

def params(box,key):
    if key=="forced":
        return torch.stack([box.truth[:,0],box.truth[:,1],box.amplitude],1)
    return box.truth
