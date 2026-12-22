"""Source simulator. Variable-density acoustic equation with unknown interfaces.

Staggered finite-volume update with damped outgoing faces and reflective
low-coordinate faces. The scheme and samples are independent of The Well.
Only compressed, masked observation layouts and the requested response are
retained for training. Units use a two-by-two physical domain.
"""
import math,os,time,json,sys
from pathlib import Path
import torch
import numpy as np
from .ranges import sha,write
from . import layout

_KERNEL=r"""
extern "C" __global__
void step(const float *p, const float *q, const float *a, const float *b,
          float *o, int n, int count, float c, float damp){
    int idx=blockDim.x*blockIdx.x+threadIdx.x;
    if(idx>=count) return;
    int i=(idx/n)%n, j=idx%n;
    float h=p[idx];
    float r=(i+1<n ? a[idx]*(p[idx+n]-h):0.f)
           +(i>0 ? a[idx-n]*(p[idx-n]-h):0.f)
           +(j+1<n ? b[idx]*(p[idx+1]-h):0.f)
           +(j>0 ? b[idx-1]*(p[idx-1]-h):0.f);
    float edge=(i==n-1 ? sqrtf(a[idx]):0.f)+(j==n-1 ? sqrtf(b[idx]):0.f);
    float drag=damp + c*edge*0.5f;
    o[idx]=h+((h-q[idx])*(1.f-drag)+c*c*r)/(1.f+drag);
}
"""
def init(batch,n,device,gen,family=None):
    def random(lo,hi):
        return lo+(hi-lo)*torch.rand((batch,1,1),device=device,generator=gen)
    def choose(k):
        return torch.randint(k,(batch,1,1),device=device,generator=gen)
    axis=(torch.arange(n,device=device)+.5)*(2/n)-1
    x=axis[None,:,None]
    y=axis[None,None,:]
    def field():
        v=random(1.,7.)
        z=random(1.,7.)
        w=random(.12,2.2)
        r=(x-random(-1,1))**2+(y-random(-1,1))**2
        f=(v+(z-v)*torch.exp(-.5*r/w.square()))
        a=(x+1.)/2
        b=(y+1.)/2
        lin=(1-a)*((1-b)*v+b*z)+a*((1-b)*random(1.,7.)+b*random(1.,7.))
        k=choose(4)
        return torch.where(k==0,lin,torch.where(k==1,f,v))
    split=torch.where(choose(2)==0,x,y)
    rho=torch.where(split<random(-.8,.8),field(),field()).contiguous()
    label=choose(2) if family is None else torch.full((batch,1,1),family,device=device)
    # Random compact annular displacement, at rest.
    p=torch.zeros_like(rho)
    count=choose(3)+1
    for j in range(3):
        dist=torch.sqrt((x-random(-.95,.95))**2+(y-random(-.95,.95))**2)
        width=random(.05,.15)
        rad=width+.01+(.29-width)*random(0.,1.)
        u=(dist-rad)/width
        p+=((u.abs()<=1)&(count>j))*(random(.5,2.)+torch.cos(math.pi*u))
    count=label*choose(15)
    for j in range(14):
        ang=random(-math.pi/4,math.pi/4)
        dx=x-random(-.95,.95)
        dy=y-random(-.95,.95)
        d1=(ang.cos()*dx+ang.sin()*dy)/random(.025,.30)
        d2=(-ang.sin()*dx+ang.cos()*dy)/random(.025,.30)
        mask=(count>j)&(d1.square()+d2.square()<=1)
        rho=torch.where(mask,random(-1.,10.).exp(),rho)
        p.masked_fill_(mask,0.)
    return p.contiguous(),rho.contiguous(),label.flatten()

def fields(p,rho):
    # Squared speeds are harmonic face averages.
    a=8./(rho+rho.roll(-1,1))
    b=8./(rho+rho.roll(-1,2))
    a[:,-1]=4./rho[:,-1]
    b[:,:,-1]=4./rho[:,:,-1]
    return a.contiguous(),b.contiguous()

def step_cpu(p,q,a,b,c,damp):
    dx=(p.roll(-1,1)-p)*a
    dy=(p.roll(-1,2)-p)*b
    dx[:,-1]=0
    dy[:,:,-1]=0
    r=dx-dx.roll(1,1)+dy-dy.roll(1,2)
    drag=torch.full_like(p,damp)
    drag[:,-1]+=a[:,-1].sqrt()*(c/2)
    drag[:,:,-1]+=b[:,:,-1].sqrt()*(c/2)
    return p+((p-q)*(1-drag)+c*c*r)/(1+drag)

def rollout(batch,n,seed,device,debug=False,archive=layout):
    if n%20:raise ValueError("resolution")
    gen=torch.Generator(device=device).manual_seed(seed)
    p,rho,label=init(batch,n,device,gen)
    q=p.clone()
    o=torch.empty_like(p)
    a,b=fields(p,rho)
    sub=math.ceil(n/101*math.sqrt(4*math.e)/.625)
    c=n/(101*sub)
    assert c*math.sqrt(4*math.e)<.70711
    damp=.0008
    use_cuda=p.is_cuda
    if use_cuda:
        import cupy as cp
        fn=cp.RawKernel(_KERNEL,"step")
        stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream or 0)
        args={v.data_ptr():cp.from_dlpack(v) for v in (p,q,a,b,o)}
        if debug:
            check=step_cpu(p,q,a,b,c,damp)
    pool=lambda w: w.reshape(batch,20,n//20,20,n//20).mean((2,4))
    buf=[]
    for i in range(52*sub):
        if use_cuda:
            ptr=tuple(args[v.data_ptr()]for v in (p,q,a,b,o))
            fn(((p.numel()+255)//256,),(256,),ptr+(np.int32(n),np.int32(p.numel()),
              np.float32(c),np.float32(damp)),stream=stream)
            if i==0 and debug:torch.testing.assert_close(o,check,atol=2.e-6,rtol=2.e-6)
        else:
            o=step_cpu(p,q,a,b,c,damp)
        q,p,o=p,o,q
        if (i+1)%sub==0 and (i+1)//sub>=10:
            buf.append(pool(p))
    stack=torch.stack(buf,1)
    if not torch.isfinite(stack).all() or stack.abs().max()>100:
        raise ValueError("unstable solution")
    speed=2./rho.sqrt()
    truth=torch.stack((speed.mean((1,2)),speed.std((1,2)),label.float()),1)
    return archive.compress(stack,truth)


def simulate(root,slot,batches,batch,n,offset=0,extended=0):
    device="cuda"
    torch.set_num_threads(1)
    from . import paired
    target=root/("widewave" if extended else "wave")
    target.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    for k in range(offset,offset+batches):
        dest=target/f"s{slot:02d}.{k:04d}.npz"
        if dest.exists():
            continue
        seed=2415000+8*k+slot+1000000*extended
        data=rollout(batch,n,seed,device,debug=(k==offset),archive=paired if extended else layout)
        cpu={name:v.cpu().numpy()for name,v in data.items()}
        tmp=dest.with_suffix(".tmp")
        with tmp.open("wb")as f:
            np.savez(f,**cpu,seed=seed,n=n)
        tmp.replace(dest)
        if k==offset or (k+1)%10==0:
            print(slot,k,n,batch,round(time.monotonic()-start,3),cpu["x"].std(),cpu["y"].std(),flush=True)
    print("WAVES COMPLETE",slot,flush=True)

if __name__=="__main__":
    simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
