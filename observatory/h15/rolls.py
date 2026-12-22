"""Randomized 2D Boussinesq source, an approximate prior, not the target DNS.

Periodic in x. Odd reflection of temperature anomaly and vorticity across
the plates gives Dirichlet temperature and free slip. Projected conservative
fluxes, 2/3 truncation, SSPRK3 and exact half diffusion steps. Coordinates
(x,z) in [0,2*pi] x [0,2], background T=2-z/2.
"""
import math,sys,time
from pathlib import Path
import numpy as np
import torch
from . import layout

def odd(x):
    return (x-x.flip(-1).roll(1,-1))*.5

class Box:
    def __init__(self,batch,n,seed,device="cuda",dt=.035):
        self.n=n
        self.dt=dt
        self.batch=batch
        gen=torch.Generator(device=device).manual_seed(seed)
        def uniform(*s):
            return torch.rand(s,device=device,generator=gen)
        k=torch.fft.fftfreq(n,1./n,device=device)[:,None]
        l=torch.fft.rfftfreq(n,1./n,device=device)[None,:]*(math.pi/2)
        d=k*k+l*l
        # The k_z=0 plane is identically zero for odd states. With rfft2
        # an anti-Hermitian residue here is initially invisible in real
        # space, yet can grow exponentially through the buoyancy term.
        cut=(k.abs()<n/3)&(l>0)&(l<(math.pi/2)*n/3)
        k,l=k*cut,l*cut
        self.cut=cut
        self.dx=(1j*k)[None]
        self.dz=(1j*l)[None]
        self.v=torch.stack((1j*l,-1j*k),0)/d.clamp_min(1.)
        self.force=torch.stack((1j*k,-.5j*k/d.clamp_min(1.)),0)
        lr=3.88+3.35*uniform(batch)
        pr=10**(-.32+.85*uniform(batch))
        diffusivity=10**(-lr/2)
        co=torch.stack((pr.sqrt(),pr.rsqrt()),1)*diffusivity[:,None]
        # Subgrid filter for the under-resolved plume edges. An e-fold per
        # third of a time unit near the cutoff, negligible on large scales.
        rate=3*((k/(n/3))**2+(l/(n*math.pi/6))**2)**4
        # Free-slip in a thin 2D model otherwise concentrates energy in the
        # box-scale circulation. Randomized linear drag represents wall losses.
        drag=.022+.07*uniform(batch)
        dissipation=co[:,:,None,None]*d+rate
        dissipation[:,0]+=drag[:,None,None]
        self.half=torch.exp(-.5*dt*dissipation)*cut
        self.truth=torch.stack((lr,pr,drag),1)
        seq=odd(torch.randn(batch,2,n,n,device=device,generator=gen))
        f=torch.fft.rfft2(seq)
        f*=torch.exp(-d/(6+60*uniform(batch,1,1,1)))*cut
        norm=torch.fft.irfft2(f).square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1.e-7)
        scale=10**(-2.95+1.86*uniform(batch,1,1,1))
        self.state=f*(scale/norm)
        # Periodic, disjoint bin means with interpolation at bin edges.
        self.wx=weights(n,device)
        self.wz=weights(n//2,device)
        self.z=2.*(torch.arange(n//2,device=device)+.5)/n
        self.mirror=(-torch.arange(n,device=device))%n

    def rhs(self,q):
        vel=q[:,0:1]*self.v
        val=torch.fft.irfft2(torch.cat((vel,q),1))
        u,w,omega,theta=val.unbind(1)
        flux=torch.fft.rfft2(torch.stack((u*omega,u*theta,w*omega,w*theta),1))
        return (q.flip(1)*self.force-flux[:,:2]*self.dx-flux[:,2:]*self.dz)

    def step(self,q):
        a=q*self.half
        b=a+self.dt*self.rhs(a)
        c=.75*a+.25*(b+self.dt*self.rhs(b))
        q=((1/3)*a+(2/3)*(c+self.dt*self.rhs(c)))*self.half
        # Odd vertical fields satisfy q(-kx,kz) = -conj(q(kx,kz)).
        # Explicitly eliminate symmetry-breaking roundoff over long solves.
        return .5*(q-q.index_select(-2,self.mirror).conj())

    def frame(self,q):
        n=self.n
        v=torch.fft.irfft2(q[:,1].contiguous())
        v=.5*(v[:,:,:n//2]+v[:,:,1:n//2+1])-self.z+2.
        return (self.wx@v)@self.wz.T

def weights(n,device):
    edge=torch.arange(n,device=device)
    a=torch.arange(20,device=device)[:,None]*(n/20)
    return (torch.minimum(edge+1,a+n/20)-torch.maximum(edge,a)).clamp_min(0)/(n/20)


def simulate(root,slot,batches,batch,n,offset=0):
    torch.set_num_threads(1)
    target=root/"flow"
    target.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    graph=None
    dt=1/(48 if n<=64 else 72)
    for k in range(offset,offset+batches):
        dest=target/f"s{slot:02d}.{k:04d}.npz"
        if dest.exists():
            continue
        seed=4515000+8*k+slot
        with torch.cuda.stream(s):
            b=Box(batch,n,seed,dt=dt)
            if graph is None:
                box=b
                tmp=b.state.clone()
                for _ in range(4):
                    tmp=b.step(tmp)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=s):
                    tmp=box.state
                    for _ in range(2):
                        tmp=box.step(tmp)
                    box.state.copy_(tmp)
            else:
                box.state.copy_(b.state)
                box.half.copy_(b.half)
            warm=round((24+((k*17+slot*11)%32))/(2*dt))
            for _ in range(warm):
                graph.replay()
            stride=round((.125,.25,.5,.5,.5,.75,1.,.5)[(k+slot)%8]/(2*dt))
            ans=[]
            for i in range(43):
                if i:
                    for _ in range(stride):
                        graph.replay()
                ans.append(box.frame(box.state))
            stack=torch.stack(ans,1)
            clean=torch.isfinite(stack).flatten(1).all(1)&(stack.abs().amax((1,2,3))<5.)
            result=layout.compress(stack[clean],b.truth[clean])
            cpu={name:v.cpu().numpy()for name,v in result.items()}
        if len(cpu["x"])!=batch or box.state[...,0].abs().max().item()!=0.:
            print("unstable",k,len(cpu["x"]),batch,"finite",
                  torch.isfinite(stack).flatten(1).all(1).sum().item(),
                  torch.nan_to_num(stack).abs().amax((0,2,3))[::7].tolist(),flush=True)
            continue
        tmp=dest.with_suffix(".tmp")
        with tmp.open("wb")as f:
            np.savez(f,**cpu,seed=seed,n=n,elapsed=warm*2*dt,interval=stride*2*dt,proposed=batch,background=1.)
        tmp.replace(dest)
        print(slot,k,n,len(cpu["x"]),round(time.monotonic()-start,2),round(np.std(cpu["y"]),6),flush=True)
    print("ROLLS COMPLETE",slot,flush=True)

if __name__=="__main__":
    simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
