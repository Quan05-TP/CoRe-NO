"""Independent finite-volume and pseudo-spectral development source fields.

The fields, micro-steps and coefficient maps never enter a reader. All
outputs are projected to the common response interface before training.
Unlike a discretized fit to target trajectories, all data here come from
new simulator seeds. Parameter choices and limitations in SIMULATION.md.
"""
import math
import random
import torch
from .geometry import CORE, ACTIVE, PRIMARY, DEV, LONG, PAIRS
from .source import INDEX


def roll(x, shift, axis):
    return torch.roll(x,shift,axis)


def velocity(u, axis):
    return (roll(u,-1,axis)-roll(u,1,axis))*.5


def diffuse(u):
    return roll(u,1,-2)+roll(u,-1,-2)+roll(u,1,-1)+roll(u,-1,-1)-4.*u


class Solver:
    """Lengths and time refer to grid-cell and internal micro-step units."""
    def __init__(self,seed,n,side=128,device="cuda"):
        self.seed=seed
        self.gen=torch.Generator(device=device).manual_seed(seed)
        self.device=device
        self.n=n
        self.side=side
        t=torch.arange(side,device=device,dtype=torch.float32)
        self.x=t.view(1,side,1)
        self.y=t.view(1,1,side)
        k=2.*math.pi*torch.fft.fftfreq(side,device=device)
        self.ik=(1j*k[:,None]).contiguous()
        self.il=1j*2.*math.pi*torch.fft.rfftfreq(side,device=device)
        self.k2=self.ik.abs().square()+self.il.abs().square()
        self.inv=torch.where(self.k2>0,1./self.k2,0.)
        self.mask=((self.ik.abs()<2.*math.pi/3.)&(self.il.abs()<2.*math.pi/3.))

    def random(self,a=0.,b=1.):
        return torch.rand(self.n,1,1,generator=self.gen,device=self.device)*(b-a)+a

    def gaussian(self):
        return torch.randn(self.n,1,1,generator=self.gen,device=self.device)

    def colored(self,length):
        x=torch.randn(self.n,self.side,self.side,generator=self.gen,device=self.device)
        x=torch.fft.irfft2(torch.fft.rfft2(x)*(-.5*self.k2*length**2).exp())
        return (x-x.mean((1,2),True))/x.std((1,2),keepdim=True).clamp_min(.00001)

    def ellipse(self):
        # Periodic distance to a random center, then anisotropic rotation.
        a=self.random(-math.pi,math.pi)
        def dist(x):
            return (x-self.random(-.5,.5)*self.side).remainder(self.side)-self.side*.5
        x,y=dist(self.x),dist(self.y)
        q=(x*a.cos()+y*a.sin())*self.random(.75,1.35)
        r=(y*a.cos()-x*a.sin())*self.random(.7,1.5)
        return (q.square()+r.square()).sqrt()

    def wave(self,gap=6,burn=88,mode=0):
        # Heterogeneous acoustic pressure p_tt = K div(rho^{-1} grad p).
        # Face fluxes use harmonic averaging of inverse density. Global CFL
        # bound from the row sums, including at sharp jumps.
        den=(.24*self.colored(self.random(4.,17.))).exp().clamp(.55,1.8)
        c=self.random(.19,.415)*(.12*self.colored(self.random(4.,21.))).exp()
        p=0.
        for j in range(5):
            r=self.ellipse()
            enabled=(self.random()>.35).float()if j else 1.
            q=(r-self.random(2.,18.))/self.random(.85,4.)
            amp=self.random(.2,1.7)*(self.gaussian().sign()if mode else 1.)
            p=p+enabled*amp*torch.exp(-.5*q.square())
            flag=(self.ellipse()<self.random(3.,18.))&(self.random()<(.82 if mode else .36))
            den=torch.where(flag,self.random(.55,2.3),den)
            c=torch.where(flag,self.random(.12,.51),c)
        if mode==2:
            p=p+.22*self.colored(self.random(.95,5.))
        c=c.clamp(.1,.445)
        K=den*c.square()
        tx=2./(den+roll(den,-1,-2))
        ty=2./(den+roll(den,-1,-1))
        def acc(p):
            fx=tx*(roll(p,-1,-2)-p)
            fy=ty*(roll(p,-1,-1)-p)
            return K*(fx-roll(fx,1,-2)+fy-roll(fy,1,-1))
        visc=self.random(.0003,.018)
        last=p+.5*acc(p)
        frames=[]
        for j in range(burn+10*gap+1):
            if j>=burn and (j-burn)%gap==0:
                frames.append(p)
            v=p-last
            p,last=p+v+acc(p)+visc*diffuse(v),p
        return torch.stack(frames,dim=1)

    def tracer(self,gap=8,burn=55,mode=0):
        # Tracer in a slowly evolving divergence-free field. Antidiffusive
        # interpolation with a monotonicity limiter, periodic in both axes.
        psi=self.colored(self.random(3.,15.))
        a=self.random(.8,2.2)
        z=self.colored(self.random(1.,7.))
        p=(a*z).tanh()
        if mode==1:p=1.-(-a*z.square()).exp()
        if mode==2:p=z
        direction=self.random(-math.pi,math.pi)
        u,v=velocity(psi,-1),-velocity(psi,-2)
        amp=(u.square()+v.square()).mean((1,2),True).sqrt().clamp_min(.00001)
        speed=self.random(.3,1.55)
        u0=speed*(u/amp+.45*direction.cos())
        v0=speed*(v/amp+.45*direction.sin())
        damp=self.random(.001,.012)
        period=self.random(.001,.04)
        forcing=self.colored(self.random(1.,5.))*self.random(.0,.007)
        cells=self.side*self.side
        def advect(p,u,v,correction=None):
            x,y=self.x-u,self.y-v
            i,j=x.floor().long(),y.floor().long()
            dx,dy=x-i,y-j
            idx=torch.stack([self.side*(a%self.side)+b%self.side
                             for a,b in ((i,j),(i+1,j),(i,j+1),(i+1,j+1))],1)
            w=p.view(self.n,cells).gather(1,idx.flatten(1)).view_as(idx)
            a,b,c,d=w.unbind(1)
            q=(a+(b-a)*dx)*(1.-dy)+(c+(d-c)*dx)*dy
            if correction is not None:q=(q+correction).clamp(w.amin(1),w.amax(1))
            return q
        frames=[]
        for j in range(burn+10*gap+1):
            if j>=burn and (j-burn)%gap==0:
                frames.append(p)
            u,v=u0*(j*period).cos(),v0*(j*period).cos()
            forward=advect(p,u,v)
            back=advect(forward,-u,-v)
            q=advect(p,u,v,.5*(p-back))
            p=q+damp*diffuse(q)+forcing
        return torch.stack(frames,dim=1)

    def active(self,gap=6,burn=48,mode=0):
        # Vorticity and density on the torus, with buoyancy feedback. Each
        # step uses a spatially uniform, trajectory-specific timestep set
        # before sampling the window. Check the CFL envelope on return.
        w=self.colored(self.random(2.,7.))*.14
        theta=(self.colored(self.random(1.25,6.))*self.random(.8,4.)).tanh()
        nu=self.random(.014,.072)
        kappa=self.random(.004,.048)
        buoy=self.random(.001,.012)
        flow=self.random(.08,.4)
        state=torch.fft.rfft2(torch.stack([w,theta],1))*self.mask
        def rhs(z):
            om,t=z.unbind(1)
            psi=self.inv*om
            v1,v2,ox,oy,tx,ty=torch.fft.irfft2(torch.stack([
                self.il*psi,-self.ik*psi,self.ik*om,self.il*om,self.ik*t,self.il*t],1)).unbind(1)
            v1=v1+flow
            x,y=torch.fft.rfft2(torch.stack([v1*ox+v2*oy,v1*tx+v2*ty],1)).unbind(1)
            rate=torch.stack([buoy*self.ik*t-x-nu*self.k2*om,
                              -y-kappa*self.k2*t],1)*self.mask
            return rate,(v1.abs()+v2.abs()).amax((1,2),True)
        frames=[]
        _,u0=rhs(state)
        step=.32/(u0[:,None]+1.3)
        peak=torch.zeros_like(u0)
        for j in range(burn+10*gap+1):
            if j>=burn and (j-burn)%gap==0:
                frames.append(torch.fft.irfft2(state[:,1]))
            k1,m=rhs(state)
            peak=torch.maximum(peak,m)
            k2,_=rhs(state+step*k1)
            k3,_=rhs(state+.25*step*(k1+k2))
            state=state+step/6.*(k1+k2+4.*k3)
        self.cfl=(peak*step[:,0]).amax()
        if not self.cfl<1.:raise ArithmeticError("tracer CFL")
        return torch.stack(frames,dim=1)


def observe(array, layout, repetitions, seed, active):
    """Reuse a field under many positions, never cross the train/test split."""
    n,nt,h,w=array.shape
    assert nt==11 and h==w
    device=array.device
    gen=torch.Generator(device=device).manual_seed(seed)
    def index(end):
        return torch.randint(end,(n,repetitions,1),generator=gen,device=device)
    def value():
        return torch.rand(n,repetitions,1,generator=gen,device=device)
    pitch=1+index(3)
    i,j=index(h),index(h)
    assert 2*18*3<h
    sites=torch.as_tensor(layout.sites(),device=device)
    if active:
        candidates=torch.tensor(PAIRS,device=device)
        ids=index(len(PAIRS))
        last=candidates[ids.squeeze(-1)]+23
        xyz=torch.cat((sites[None,None,:23].expand(n,repetitions,-1,-1),sites[last]),2)
        code=torch.tensor([INDEX[layout,a]for a in range(45)],device=device)[ids]
    else:
        xyz=sites[list(layout.ids())][None,None]
        code=torch.full_like(pitch,INDEX[layout,0])
    # Shift the last observed clock so that +1 and +2 *native* labels
    # exist even for a five-frame, step-two observation history.
    depth=-layout.times()[0]
    last=depth+index(9-depth)
    x=(i+xyz[...,0]*pitch)%h
    y=(j+xyz[...,1]*pitch)%h
    obs=torch.tensor(layout.times(),device=device)
    tick=last+obs
    who=torch.arange(n,device=device)[:,None,None,None]
    a=array[who,tick[...,None],x[:,:,None],y[:,:,None]].reshape(n,repetitions,75)
    target=torch.as_tensor(CORE,device=device)
    row=(i+target[:,0]*pitch)%h
    col=(j+target[:,1]*pitch)%h
    steps=last+torch.arange(-1,3,device=device)
    dy=torch.diff(array[who,steps[...,None],row[:,:,None],col[:,:,None]],dim=2)
    dt=(value()*4.6-4.).exp()
    jitter=(value()*9.-12.).exp()
    noise=torch.randn(a.shape,generator=gen,device=device)
    a=a+jitter*a.std(2,keepdim=True)*noise
    return torch.cat([a,code.float(),dt,dy.flatten(2)],2).reshape(-1,125)


def chunk(slot,stage,i,count=128,side=128,device="cuda",transform=None):
    assert 0<=slot<8 and 0<=i<1000 and 0<=stage<20
    seed=790000000+stage*1000000+100000*slot+i*90
    rng=random.Random(seed)
    mode=(i+3*slot)%8
    solver=Solver(seed,count,side,device)
    if mode<4:
        a=solver.wave(rng.choice([3,5,7,9,13]),rng.randrange(24,120),rng.randrange(3))
    elif mode<6:
        a=solver.tracer(rng.choice([2,4,6,9]),rng.randrange(18,55),rng.randrange(3))
    else:
        a=solver.active(rng.choice([4,7,10,14,19]),rng.randrange(28,76))
    if not torch.isfinite(a).all() or a.abs().amax()>100.:
        raise ArithmeticError(("unstable",slot,i,seed))
    if transform is not None:return transform(a,rng,seed,slot,i)
    out=[]
    for j in range(16):
        if j<6:
            lay=PRIMARY[(i*6+slot*5+j)%12]
        elif j<9:lay=LONG[(i*2+slot+j)%6]
        elif j<12:lay=rng.choice(DEV)
        else:lay=ACTIVE[(i*2+j+slot)%6]
        out.append(observe(a,lay,8,seed+j+1,j>=12))
    rows=torch.cat(out)
    assert rows.shape==(count*128,125) and torch.isfinite(rows).all()
    return rows


def generate(slot,stage,blocks=16,count=128,device="cuda"):
    return torch.cat([chunk(slot,stage,i,count=count,device=device) for i in range(blocks)])
