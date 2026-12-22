"""A square convection source with rigid plates and insulated side walls.

Dimensionless free-fall time. Extend stream function and vorticity oddly
in both directions, and temperature anomaly evenly in x and oddly in z.
The truncation enforces free slip before the velocity trace projection.
A double parity projection enforces no slip on the four sides. Use a
truncated and filtered Galerkin prior, not a reference DNS.
"""
import math,sys,time
from pathlib import Path
import numpy as np,torch
from observatory.h15 import rolls,pack
from observatory.h16.cases import PLANS

def constraints(n,device):
    # Real sine sine stream function with modes a,b=1..floor((n-1)/3).
    # With V_ab proportional to pi*sqrt(a²+b²) psi_ab, kinetic energy
    # is diagonal and uniform. Project V into the null space of the four
    # tangential velocity traces. Redundant corner conditions are retained.
    k=(n-1)//3
    ids=np.arange(1,k+1)
    a,b=np.meshgrid(ids,ids,indexing="ij")
    f=np.sqrt(a*a+b*b).astype(float)
    A=[]
    for parity in (0,1):
        for i in ids:A.append((a==i)*(b%2==parity)*b/f)
        for i in ids:A.append((b==i)*(a%2==parity)*a/f)
    D=np.stack(A).reshape(-1,k*k)
    sieve=D.T@np.linalg.pinv(D@D.T,rcond=1.e-10,hermitian=True)
    w=np.pi*f.flatten()
    # vorticity = |k|² psi. The velocity coordinates are vorticity / |k|.
    transform=np.eye(k*k)-(w[:,None]*sieve)@(D/w[None])
    check=np.max(abs(D/w[None]@transform))
    if check>2.e-8:raise ValueError(("wall solve",check))
    return (torch.as_tensor(transform.T,dtype=torch.float32,device=device).contiguous(),k)

class Domain(rolls.Box):
    def __init__(self,n,batch,dt=.02,device="cuda",strength=3.8):
        if n%2 or n<32:raise ValueError(n)
        self.n=n
        self.dt=dt
        self.wall=False
        self.batch=batch
        self.device=device
        ix=torch.fft.fftfreq(n,1/n,device=device)[:,None]
        iz=torch.fft.rfftfreq(n,1/n,device=device)[None,:]
        k,l=ix*math.pi,iz*math.pi
        cut=(ix.abs()<n/3)&(iz>0)&(iz<n/3)
        self.mask=cut
        d=k.square()+l.square()
        self.d=d
        self.dx=(1j*k*cut)[None]
        self.dz=(1j*l*cut)[None]
        self.v=torch.stack([self.dz[0],-self.dx[0]],0)/d.clamp_min(1.)
        self.force=torch.stack([self.dx[0],self.v[1]],0)
        self.mirror=(-torch.arange(n,device=device))%n
        self.decay=strength*((ix*3/n)**2+(iz*3/n)**2)**4
        self.temperature=rolls.weights(n//2,device)
        self.background=1.-(torch.arange(20,device=device)+.5)/20
        self.project,self.k=constraints(n,device)
        self.edge=ix.abs().long().clamp(1,self.k).flatten()-1
        self.edge_sign=ix.sign()
        self.reset(1743100)

    def enforce(self,q):
        # Mean horizontal vorticity is zero. An even temperature is purely
        # imaginary under the joint Fourier transform. Vorticity odd in
        # both variables is purely real.
        k=self.k
        antisym=.5*(q[:,0].real-q[:,0].real.index_select(1,self.mirror))
        even=.5*(q[:,1].imag+q[:,1].imag.index_select(1,self.mirror))
        b=antisym[:,1:k+1,1:k+1].reshape(len(q),k*k)
        omega=(b@self.project).reshape(-1,k,k)
        omega=torch.nn.functional.pad(omega,(1,self.n//2-k))
        w=omega.index_select(1,self.edge)*self.edge_sign*self.mask
        return torch.stack((w.to(torch.complex64),1j*even*self.mask),1)

    def reset(self,seed):
        gen=torch.Generator(device=self.device).manual_seed(seed)
        def u(a,b):
            return a+(b-a)*torch.rand((self.batch,1,1),device=self.device,generator=gen)
        lr=u(6.8,9.25)
        logpr=u(-1.,1.)
        pr=10.**logpr
        kappa=10.**(-.5*lr)*pr.rsqrt()
        coeff=torch.stack((kappa*pr,kappa),1)
        half=torch.exp(-.5*self.dt*(coeff*self.d+self.decay))*self.mask
        n=self.n
        x=torch.randn((self.batch,2,n,n),generator=gen,device=self.device)
        f=torch.fft.rfft2(x)*torch.exp(-self.d/u(200.,2100.)[:,None])
        x0=self.enforce(f)
        sd=torch.fft.irfft2(x0).square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1.e-7)
        amp=10.**u(-2.45,-.99)[:,None]
        state=x0*amp/sd
        self.truth=torch.cat([lr.flatten(1),logpr.flatten(1),amp.flatten(1)],1)
        if hasattr(self,"half"):
            self.half.copy_(half)
            self.state.copy_(state)
        else:
            self.half=half
            self.state=state

    def step(self,q):
        a=q*self.half
        b=a+self.dt*self.rhs(a)
        c=.75*a+.25*(b+self.dt*self.rhs(b))
        y=((1/3)*a+(2/3)*(c+self.dt*self.rhs(c)))*self.half
        return self.enforce(y)

    def frame(self,q):
        v=torch.fft.irfft2(q[:,1].contiguous())
        m=self.n//2
        s=.25*(v[:,:m,:m]+v[:,1:m+1,:m]+v[:,:m,1:m+1]+v[:,1:m+1,1:m+1])
        return (self.temperature@s)@self.temperature.T+self.background

    def wall_error(self):
        m=self.n//2
        v=torch.fft.irfft2(self.state[:,:1]*self.v)
        return float(torch.maximum(v[:,:,:,::m].abs().max(),v[:,:,::m].abs().max()))


def episode(box,step,stride,burn):
    for j in range(burn):step()
    # Simulated fields are also used as intermediate supervision, shared
    # with all supervised controls. Only the 75 exterior entries go in.
    frames={}
    for j in range(27):
        if j:
            for _ in range(stride):step()
        if 24-j in (24,16,8,4,3,2,1,0,-1,-2):frames[24-j]=box.frame(box.state)
    return summarize(frames)

def summarize(frames):
    out={}
    F=torch.stack(list(frames.values()),1)
    for name in PLANS:
        x,z,t,_=pack.layout(name).T
        ids=[list(frames).index(-int(j))for j in t]
        out[name]=F[:,ids,x,z]
    # Positions 5:15 are always missing. We generate these values for
    # training only and charge the exact same labels to every method.
    out["y"]=(frames[-2]-frames[-1])[:,8:12,8:12].flatten(1)
    out["hidden"]=torch.stack([(frames[i-1]-frames[i])[:,5:15,5:15]
                        for i in (4,2,1,0,-1)],1)
    if not torch.equal(out["hidden"][:,-1,3:7,3:7].flatten(1),out["y"]):raise ValueError("offset")
    if not torch.equal(out[PLANS[0]][:,:16],out[PLANS[1]][:,:16]):raise ValueError("pilot")
    return out

def save(data,f,**fields):
    raw={k:x.detach().cpu().numpy()for k,x in data.items()}
    if any(not np.isfinite(q).all()for q in raw.values()):raise ValueError("finite")
    tmp=f.with_suffix(".writing")
    with tmp.open("wb")as g:np.savez(g,**raw,**fields)
    tmp.replace(f)

def config(slot,index):
    return [(48,24,3.05),(64,28,3.85),(72,32,4.8),(80,36,6.45)][(slot+index//8)%4]

def simulate(root,slot,count=32,bs=256):
    dest=root/"cavity"
    dest.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    t=time.monotonic()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        grid=None
        for i in range(count):
            f=dest/f"s{slot:02d}.{i:04d}.npz"
            if f.exists():continue
            seed=17120300+8*i+slot
            c=config(slot,i)
            n,stride,strength=c
            if c!=grid:
                grid=c
                box=Domain(n,bs,dt=.5/stride,strength=strength)
                box.reset(seed)
                q=box.state.clone()
                for _ in range(4):q=box.step(q)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    box.state.copy_(box.step(box.step(box.state)))
                graph.replay()
                graph.replay()
                torch.testing.assert_close(box.state,q,atol=.0002,rtol=.003)
            box.reset(seed)
            cadence=(.5,.75,.875,1.,1.,1.,1.125,1.25)[(i*3+slot)%8]
            burn=round(stride*(8.+(slot*13+i*7)%26))
            duration=round(stride*cadence)
            data=episode(box,graph.replay,duration,burn)
            wall=box.wall_error()
            if wall>.0002 or box.frame(box.state).abs().max()>3.:raise ValueError((seed,wall))
            save(data,f,params=box.truth.cpu().numpy(),seed=seed,n=n,wall=wall,
                 dt=box.dt,cadence=duration/stride,burn=burn/stride)
            if i%3==0 or i==count-1:
                print(slot,i,seed,n,round(time.monotonic()-t,2),wall,
                      round(float(data["y"].std()),5),flush=True)
    print("CAVITY COMPLETE",slot,flush=True)

if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
