"""Variable speed, unknown medium training. Scalar second-order wave equation.

Units are cells of the reporting grid per stored frame. The interior
stencil uses fourth order in space and centered second order in time.
A first-order one-way condition is applied at each edge. The one-cell
interior strip uses a standard three point stencil normal to the edge.
"""
from pathlib import Path
import math,sys,time
import numpy as np
import torch
from ..h15 import rolls
from ..h17 import cavity
from . import pairs

N=128
BATCH=384
NSTEPS=48
BASE={"strata":19211000,"bumps":19221000}
MAX_SPEED=1.39


def start(n,bs,seed,kind,device="cuda"):
    g=torch.Generator(device=device).manual_seed(seed)
    def rand(*s):return torch.rand(bs,*s,generator=g,device=device)
    def integer(a,b,*s):return torch.randint(a,b,(bs,*s),generator=g,device=device)
    c=(torch.arange(n,dtype=torch.float32,device=device)+.5)/n
    x=c[None,:,None]
    y=c[None,None,:]
    def gauss(x0,y0,s):
        return torch.exp(-.5*(((x-x0)/s).square()+((y-y0)/s).square()))
    k=integer(1,8,1,1)
    p=torch.zeros((bs,n,n),device=device)
    for j in range(7):
        margin=.097 if kind=="strata"else .169
        center=margin+(1.-2.*margin)*rand(2,1,1)
        s=(.030 if kind=="strata"else .025)+.046*rand(1,1)
        amp=.82+.38*rand(1,1)
        p=p+(j<k)*amp*gauss(center[:,0],center[:,1],s)
    if kind=="strata":
        p=p/p.amax((1,2),keepdim=True)
        layers=integer(2,9,1,1)
        v=.38+.59*rand(8,1,1)
        speed=v[:,0].expand(bs,n,n)
        for j in range(1,8):
            freq=integer(1,4,1,1)
            phase=rand(1,1)
            q=.14+.27*rand(1,1)
            boundary=(j+q*torch.cos(2*math.pi*(freq*x+phase)))/layers
            speed=torch.where((j<layers)&(y>=boundary),v[:,j],speed)
        # Vary orientation while preserving the positive speed bounds.
        speed=torch.where(rand(1,1)<.16,speed.transpose(1,2),speed)
    elif kind=="bumps":
        speed=.54+.36*rand(1,1)
        for cx,cy in ((.25,.25),(.75,.25),(.25,.75),(.75,.75)):
            a,b=rand(2,1,1).unbind(1)
            factor=(rand(1,1)-.32)*.75
            speed=speed+factor*gauss(cx+(a-.5)*.29,cy+(b-.5)*.29,.055+.21*rand(1,1))
        # Some sources have weak negative side lobes.
        correction=.012*rand(1,1)
        v=torch.nn.functional.avg_pool2d(p[:,None],11,stride=1,padding=5)[:,0]
        p=p+correction*(p-v)
    else:raise ValueError(kind)
    speed=(speed*(.9+.22*rand(1,1))).clamp_(.255,MAX_SPEED).contiguous()
    params=torch.stack([speed.mean((1,2)),speed.std((1,2)),k[:,0,0].float()],1)
    return p.contiguous(),speed,params


def substeps(n,interval):
    return int(math.ceil(MAX_SPEED*interval*n/(20*.53)))


def laplace(a):
    # This reference is independent of the CUDA implementation.
    def axis(dim):
        v=a.transpose(2,dim)
        d=torch.diff(v,n=2,dim=2)
        out=torch.cat([d[:,:,:1],d[:,:,1:-1]-torch.diff(d,n=2,dim=2)/12,d[:,:,-1:]],2)
        return out.transpose(2,dim)
    return axis(1)[:,:,1:-1]+axis(2)[:,1:-1]


def reference(p,q,r,init=False):
    if init:y=p.clone()
    else:y=2*p-q
    t=.5 if init else 1.
    y[:,1:-1,1:-1]+=t*r[:,1:-1,1:-1].square()*laplace(p)
    def side(s,k,u,v):
        rs=r[:,s,k]
        y[:,s,k]=p[:,u,v]+(rs-1)/(rs+1)*(y[:,u,v]-p[:,s,k])
    inner=slice(1,-1)
    for i,j in ((0,1),(-1,-2)):
        side(i,inner,j,inner)
        side(inner,i,inner,j)
    for i,j in ((0,1),(-1,-2)):
        for s,k in ((0,1),(-1,-2)):
            y[:,i,s]=.5*(y[:,j,s]+y[:,i,k])
    return y


WAVE=r"""
extern "C" __global__ void interior(const float* p,const float* q,const float* r,
        float* y,int n,int size,int first){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=size)return;
    int a=(i/n)%n,b=i%n;
    if(a==0 || a==n-1 || b==0 || b==n-1)return;
    float w=p[i],x=p[i+n]+p[i-n]-2.f*w,z=p[i+1]+p[i-1]-2.f*w;
    if(a>=2 && a<n-2)x=(16.f*x-(p[i+2*n]+p[i-2*n]-2.f*w))/12.f;
    if(b>=2 && b<n-2)z=(16.f*z-(p[i+2]+p[i-2]-2.f*w))/12.f;
    y[i]=(first?w:2.f*w-q[i])+(first?.5f:1.f)*r[i]*r[i]*(x+z);
}

extern "C" __global__ void mur(const float* p,const float* r,float* y,int n,int batch){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=batch*4*(n-2))return;
    int axis=i/(n-2)%4;
    int m=i/(4*(n-2))*n*n;
    int t=i%(n-2)+1;
    int d=axis<2?n:1;
    int k=m+(axis<2?t:t*n)+(axis%2?d*(n-1):0);
    if(axis%2)d=-d;
    y[k]=p[k+d]+(r[k]-1.f)/(r[k]+1.f)*(y[k+d]-p[k]);
}

extern "C" __global__ void corners(float* y,int n,int batch){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=batch*4)return;
    int b=(i%2),a=i/2%2;
    int k=i/4*n*n+(n-1)*(a*n+b);
    y[k]=.5f*(y[k+(a?-n:n)]+y[k+(b?-1:1)]);
}
"""


def solver(p,speed,interval,check=False,refinement=1):
    import cupy as cp
    bs,n,_=p.shape
    steps=refinement*substeps(n,interval)
    r=speed*(interval*n/(20.*steps))
    if float(r.max())>.531:raise ValueError("CFL")
    tensors=[p,torch.zeros_like(p),torch.zeros_like(p)]
    v=[cp.from_dlpack(u) for u in tensors]
    ratio=cp.from_dlpack(r)
    k1,k2,k3=[cp.RawKernel(WAVE,key)for key in ("interior","mur","corners")]
    stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream or 0)
    size=int(p.numel())
    def launch(K,count,*args):
        K(((count+255)//256,),(256,),args,stream=stream)
    n0,b0,m0=map(np.int32,(n,bs,size))
    counter=0
    def step():
        nonlocal counter
        a,b,c=counter%3,(counter-1)%3,(counter+1)%3
        launch(k1,size,v[a],v[b],ratio,v[c],n0,m0,np.int32(counter==0))
        launch(k2,bs*4*(n-2),v[a],ratio,v[c],n0,b0)
        launch(k3,bs*4,v[c],n0,b0)
        if check and counter<5:
            raw=reference(tensors[a],tensors[b],r,init=counter==0)
            torch.testing.assert_close(tensors[c],raw,atol=1.5e-6,rtol=2.e-6)
        counter+=1
        return tensors[c]
    return step,steps


def generate(kind,n,bs,seed,cut,interval,check=False,full=False):
    p,speed,params=start(n,bs,seed,kind)
    step,steps=solver(p,speed,interval,check)
    w=rolls.weights(n,"cuda")
    frames={}
    for j in range(cut+4):
        k=cut-j
        if full or k in pairs.REQUIRED:frames[k]=(w@p)@w.T
        if j<cut+3:
            for _ in range(steps):p=step()
    if not torch.isfinite(p).all()or p.abs().max()>10.:raise ValueError("amplitude")
    if full:return torch.stack(list(frames.values()),1),params
    return pairs.pair(frames),params.repeat_interleave(2,0).cpu().numpy()


def config(kind,slot,i):
    t=(slot+5*i)%8
    interval=(.80,.92,1.,1.,1.,1.,1.09,1.21)[t]
    center=18 if kind=="strata"else 13
    cut=max(12,center+(-1,0,0,-1,0,1,2,5)[(slot*3+i*7)%8])
    return N,cut,interval


def simulate(root,slot,kind,count=NSTEPS,bs=BATCH):
    dest=root/kind
    dest.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    torch.set_num_threads(1)
    for i in range(count):
        f=dest/f"s{slot:02d}.{i:04d}.npz"
        if f.exists():continue
        n,cut,interval=config(kind,slot,i)
        seed=BASE[kind]+8*i+slot
        d,par=generate(kind,n,bs,seed,cut,interval,i==0)
        cavity.save(d,f,params=par,n=n,seed=seed,cut=cut,cadence=interval,steps=substeps(n,interval))
        if i%8==0 or i==count-1:
            print(kind,slot,i,round(time.monotonic()-t,1),float(d["y"].std()),flush=True)
    print(kind,"DONE",slot,flush=True)

if __name__=="__main__":simulate(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],*map(int,sys.argv[4:]))
