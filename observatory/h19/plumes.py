"""3D Boussinesq training prior with omitted transverse flow.

Galerkin layers on a horizontally periodic slab. Fourier indices are in
z,x,y order, reduced only in y. Horizontal velocities are even vertically,
w and temperature anomaly are odd. The Gram projection sets the two
horizontal boundary velocities to zero within the divergence-free
subspace. A different random horizontal shift and slice is used in each
episode. Only scalar temperatures are delivered to the model.
"""
from pathlib import Path
import math,sys,time
import torch
import numpy as np
from ..h15.rolls import weights
from ..h17 import cavity
from . import pairs

BASE=19381000
NSTEPS=32
BATCH=16
VIEWS=8


def fft(a):return torch.fft.rfftn(a,dim=(-3,-2,-1))
def real(a):return torch.fft.irfftn(a,dim=(-3,-2,-1))


class Slab:
    def __init__(self,n,aspect,dt,device="cuda"):
        if n%4 or n<16:raise ValueError("grid")
        self.n=n
        self.aspect=aspect
        self.dt=dt
        self.device=device
        d=torch.fft.fftfreq(n,d=1./n,device=device)
        h=torch.fft.rfftfreq(n,d=1./n,device=device)
        i,j,k=d[:,None,None],d[None,:,None],h[None,None,:]
        keep=(i.abs()<n/3)&(j.abs()<n/3)&(k<n/3)
        z,x,y=torch.broadcast_tensors(i*math.pi,j*(2*math.pi/aspect),k*(2*math.pi/aspect))
        lap=x*x+y*y+z*z
        self.k=torch.stack([x,y,z],0)
        self.grad=1j*self.k
        self.lap=lap
        self.inv=1./lap.clamp_min(1.e-6)
        self.keep=keep
        # For each parity of vertical mode, invert the horizontal wall
        # response to a constant horizontal impulse in that parity band.
        self.bases=[]
        for r in (0,1):
            parity=(i%2==r)&keep
            a=(parity*(1.-x*x*self.inv)).sum(0)
            b=(parity*(-x)*y*self.inv).sum(0)
            c=(parity*(1.-y*y*self.inv)).sum(0)
            inv=(a*c-b*b).clamp_min(1.e-6).reciprocal()
            self.bases.append((parity,c*inv,-b*inv,a*inv))
        self.reflect=(-torch.arange(n,device=device))%n
        self.sign=torch.tensor([1.,1.,-1.,-1.],device=device)[None,:,None,None,None]
        self.wx=weights(n//2,device)
        self.wz=weights(n//2,device)
        self.background=1.-(torch.arange(n//2,device=device)+.5)/(n//2)

    def solenoidal(self,v):
        return v-self.k*((self.k*v).sum(1)*self.inv)[:,None]

    def project(self,q):
        raw=.5*(q+self.sign*q.index_select(2,self.reflect))*self.keep
        v=self.solenoidal(raw[:,:3])
        u,w=v[:,0],v[:,1]
        dx,dy=0.,0.
        for mask,a,b,c in self.bases:
            tx,ty=(u*mask).sum(1),(w*mask).sum(1)
            dx=dx+mask*(a*tx+b*ty)[:,None]
            dy=dy+mask*(b*tx+c*ty)[:,None]
        lift=torch.stack([dx,dy,torch.zeros_like(dx)],1)
        return torch.cat((v-self.solenoidal(lift),raw[:,3:]),1)

    def start(self,batch,seed):
        device=self.device
        rng=torch.Generator(device=device).manual_seed(seed)
        def uniform(a,b):return a+(b-a)*torch.rand(batch,generator=rng,device=device)
        logRa=uniform(3.32,3.97)
        pr=10.**uniform(-.35,.19)
        nu=10.**(-.5*logRa)*pr.sqrt()
        rate=torch.stack([nu,nu,nu,nu/pr],1)[:,:,None,None,None]*self.lap
        damp=rate*self.keep
        noise=torch.randn(batch,4,self.n,self.n,self.n,generator=rng,device=device)
        radius=uniform(11.,90.)
        a=self.project(fft(noise)*torch.exp(-self.lap/radius[:,None,None,None,None]))
        amplitude=10.**uniform(-2.22,-.99)
        a=a*(amplitude/real(a).square().mean((1,2,3,4)).sqrt())[:,None,None,None,None]
        self.damp=damp
        self.truth=torch.stack((logRa,pr,amplitude),1)
        self.offset=torch.randint(self.n,(batch,),device=device,generator=rng)
        self.plane=torch.randint(self.n,(batch,),device=device,generator=rng)
        self.state=a.contiguous()

    def rhs(self,q):
        # u cross curl(u) absorbs the gradient into the pressure.
        # Temperature transport is conservative and sees dz of 1-z.
        x,y,z=self.grad
        u,v,w=q[:,0],q[:,1],q[:,2]
        pieces=real(torch.cat([q,torch.stack([y*w-z*v,z*u-x*w,x*v-y*u],1)],1))
        a,b,c,h,d,e,f=pieces.unbind(1)
        r=fft(torch.stack((b*f-c*e,c*d-a*f,a*e-b*d+h,a*h,b*h,c*h),1))
        return torch.cat([r[:,:3],(w-(r[:,3:]*self.grad).sum(1))[:,None]],1)

    def slope(self,q):
        # Project diffusion and forcing jointly. Separate damping violates
        # the two tangential wall constraints between evaluations.
        return self.project(self.rhs(q)-self.damp*q)

    def update(self,q):
        dt=self.dt
        a=q+dt*self.slope(q)
        b=.75*q+.25*(a+dt*self.slope(a))
        # Project the final state once to remove round-off accumulation.
        return self.project((q+2.*(b+dt*self.slope(b)))/3.)

    def step(self):
        self.state.copy_(self.update(self.state))

    def reset(self,other):
        for k in ("state","damp","offset","plane","truth"):
            getattr(self,k).copy_(getattr(other,k))

    def view(self):
        n=self.n
        q=real(self.state[:,3].contiguous())
        h=n//2
        values=.5*(q[:,:h]+q[:,1:h+1])+self.background[:,None,None]
        k=torch.arange(4,device=self.device)*(n//4)
        j=(k+self.plane[:,None])%n
        i=(torch.arange(n,device=self.device)+self.offset[:,None])%n
        x=values.permute(0,3,2,1)[torch.arange(len(j),device=self.device)[:,None,None],
                                  j[:,:,None],i[:,None,:]]
        return (self.wx@x.reshape(-1,h,h))@self.wz.T

    def residuals(self):
        q=self.state
        x=real(q)
        div=real((q[:,:3]*self.grad).sum(1))
        return dict(wall=x[:,:,::self.n//2].abs().max().item(),
                    div=div.abs().max().item(),peak=x.abs().max().item(),
                    count=int(not torch.isfinite(q).all()))


def config(slot,i):
    n=(24,28,32,40)[(slot+i//8)%4]
    dt={24:.05,28:.04,32:1/32,40:.025}[n]
    cadence=(.2,.3,.4,.5,.5,.55,.65,.9)[(slot+5*i)%8]
    burn=24+(slot*5+i*7)%31
    return n,2*math.pi,dt,round(cadence/dt),round(burn/dt)


def episode(box,step,burn,gap):
    for _ in range(burn):step()
    frames={}
    for j in range(12,-4,-1):
        if j in pairs.REQUIRED:frames[j]=box.view()
        if j!=-3:
            for _ in range(gap):step()
    return pairs.pair(frames)


def graph_for(box,stream):
    state=box.state.clone()
    for j in range(4):box.step()
    check=box.state.clone()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):box.step()
    box.state.copy_(state)
    for _ in range(4):graph.replay()
    torch.testing.assert_close(box.state,check,atol=.0003,rtol=.0004)
    box.state.copy_(state)
    return graph


def simulate(root,slot,count=NSTEPS,bs=BATCH):
    torch.set_num_threads(1)
    dest=root/"plumes"
    dest.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        setup=None
        for i in range(count):
            f=dest/f"s{slot:02d}.{i:04d}.npz"
            if f.exists():continue
            seed=BASE+8*i+slot
            n,aspect,dt,gap,burn=config(slot,i)
            a=Slab(n,aspect,dt)
            a.start(bs,seed)
            if setup!=(n,aspect,dt):
                box=a
                setup=(n,aspect,dt)
                graph=graph_for(box,stream)
            else:box.reset(a)
            d=episode(box,graph.replay,burn,gap)
            info=box.residuals()
            if info["wall"]>.00005 or info["div"]>.0001 or info["peak"]>2.5 or info["count"]:
                raise ValueError((seed,info))
            p=box.truth.repeat_interleave(2*VIEWS,0).cpu().numpy()
            cavity.save(d,f,params=p,n=n,seed=seed,dt=dt,burn=burn,cadence=gap*dt,**info)
            if i%4==0 or i==count-1:
                print(slot,i,n,round(time.monotonic()-t,1),float(d["y"].std()),info,flush=True)
    print("PLUMES COMPLETE",slot,flush=True)
if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
