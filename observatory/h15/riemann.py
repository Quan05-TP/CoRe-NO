"""A second independent acoustic source with characteristic TVD transport.

Third-party dataset simulations are not invoked here. Alternate second-order
directional Godunov sweeps for the first-order pressure-velocity system.
Waves see the local impedances on the two sides of an interface. One
directional update handles both propagation signs and the MC limiter.
"""
import math,time,sys
from pathlib import Path
import numpy as np
import torch
from . import waves,paired

_SWEEP=r"""
struct Interface {
    float lm;
    float rp;
};
__device__ __forceinline__ Interface jump(const float *p,const float *v,
    const float *z,int idx,int i,int n,int stride,int edge){
    int j=max(0,min(n-1,i+edge)), k=max(0,min(n-1,i+edge+1));
    int l=idx+(j-i)*stride, r=idx+(k-i)*stride;
    float dx=p[r]-p[l];
    #ifdef REFLECT_X
    float dv=(stride==n && i+edge==-1) ? (2.f*v[r]):
             (stride==n && i+edge==n-1) ? (-2.f*v[l]):(v[r]-v[l]);
    #else
    float dv=(i+edge==-1) ? (2.f*v[r]): (v[r]-v[l]);
    #endif
    float a=z[l], b=z[r], d=1.f/(a+b);
    Interface h;
    h.lm=(b*dv-dx)*d;
    h.rp=(a*dv+dx)*d;
    return h;
}
__device__ __forceinline__ float mc(float x,float y) {
    return x*y<=0 ? 0.f:copysignf(fminf(0.5f*fabsf(x+y),2.f*fminf(fabsf(x),fabsf(y))),x);
}
extern "C" __global__ void sweep(const float *p,const float *v,const float *z,
    float *po,float *vo,int n,int count,int stride,float dt){
    int idx=blockDim.x*blockIdx.x+threadIdx.x;
    if(idx>=count)return;
    int i=(idx/stride)%n;
    Interface a=jump(p,v,z,idx,i,n,stride,-2);
    Interface b=jump(p,v,z,idx,i,n,stride,-1);
    Interface c=jump(p,v,z,idx,i,n,stride,0);
    Interface d=jump(p,v,z,idx,i,n,stride,1);
    float zl=z[i ? idx-stride : idx],zr=z[i+1<n ? idx+stride : idx],zi=z[idx];
    float lambda=dt*4.f/zi;
    // Q <- Q - dt/dx [A+ dq_left + A- dq_right + F_right - F_left].
    float l1=.5f*(1.f-dt*4.f/zl)*mc(b.lm,c.lm);
    float r1=.5f*(1.f-lambda)*mc(b.rp,a.rp);
    float l2=.5f*(1.f-lambda)*mc(c.lm,d.lm);
    float r2=.5f*(1.f-dt*4.f/zr)*mc(c.rp,b.rp);
    po[idx]=p[idx]-4.f*dt*(b.rp+c.lm+r2-l2-r1+l1);
    vo[idx]=v[idx]-lambda*(b.rp-c.lm+r2*zi/zr+l2-r1-l1*zi/zl);
}
"""
def mc(x,y):
    return torch.where(x*y<=0,0.,x.sign()*torch.minimum(.5*(x+y).abs(),
                        2*torch.minimum(x.abs(),y.abs())))

def reference(p,v,z,dim,dt,both=False):
    n=p.shape[dim]
    ix=torch.arange(n,device=p.device)
    def take(t,i):return t.index_select(dim,(ix+i).clamp(0,n-1))
    def jump(i):
        delta=take(p,i+1)-take(p,i)
        left=take(v,i).clone()
        if 0<=-1-i<n and (not both or dim==1):
            left.select(dim,-1-i).neg_()
        right=take(v,i+1).clone()
        if both and dim==1 and 0<=n-1-i<n:
            right.select(dim,n-1-i).neg_()
        diff=right-left
        a,b=take(z,i),take(z,i+1)
        return (b*diff-delta)/(a+b),(a*diff+delta)/(a+b)
    a,b,c,d=map(jump,[-2,-1,0,1])
    l=take(z,-1)
    r=take(z,1)
    q=4*dt
    l1=.5*(1-q/l)*mc(b[0],c[0])
    r1=.5*(1-q/z)*mc(b[1],a[1])
    l2=.5*(1-q/z)*mc(c[0],d[0])
    r2=.5*(1-q/r)*mc(c[1],b[1])
    return p-q*(b[1]+c[0]+r2-l2-r1+l1),v-q/z*(b[1]-c[0]+r2*z/r+l2-r1-l1*z/l)


def rollout(n,batch,seed,check=False,shift=False):
    import cupy as cp
    device="cuda"
    gen=torch.Generator(device=device).manual_seed(seed)
    if shift:
        from .contrast import domain
        p,rho,label=domain(batch,n,device,gen)
    else:p,rho,label=waves.init(batch,n,device,gen)
    u,w=torch.zeros_like(p),torch.zeros_like(p)
    q,v,o=torch.empty_like(p),torch.empty_like(u),torch.empty_like(w)
    z=2*rho.sqrt()
    fn=cp.RawKernel(("#define REFLECT_X 1\n" if shift else "")+_SWEEP,"sweep")
    channel={a.data_ptr():cp.from_dlpack(a) for a in (p,u,w,z,q,v,o)}
    stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream or 0)
    nsub=math.ceil(n/101*2*math.sqrt(math.e)/.89)
    dt=n/(101*nsub)
    def step(a,b,c,d,dim):
        args=tuple(channel[t.data_ptr()]for t in (a,b,z,c,d))
        stride=n if dim==1 else 1
        fn(((p.numel()+255)//256,),(256,),args+(np.int32(n),np.int32(p.numel()),
               np.int32(stride),np.float32(dt)),stream=stream)
    frames=[]
    velocity=[]
    def pool(x):return x.reshape(batch,20,n//20,20,n//20).mean((2,4))
    for j in range(52*nsub):
        if j%2:
            step(p,w,q,o,2)
            step(q,u,p,v,1)
            if check and j==1:
                a,b=reference(q,u,z,1,dt,shift)
                torch.testing.assert_close(a,p,atol=1.e-5,rtol=1.e-5)
                torch.testing.assert_close(b,v,atol=1.e-5,rtol=1.e-5)
        else:
            step(p,u,q,v,1)
            step(q,w,p,o,2)
            if check and j==0:
                a,b=reference(q,w,z,2,dt,shift)
                torch.testing.assert_close(a,p,atol=1.e-5,rtol=1.e-5)
                torch.testing.assert_close(b,o,atol=1.e-5,rtol=1.e-5)
        u,v=v,u
        w,o=o,w
        if (j+1)%nsub==0:
            k=(j+1)//nsub
            if k>=10:frames.append(pool(p))
            if 42<=k<=50:
                velocity.append(torch.stack([pool(u),pool(w)],1))
    stack=torch.stack(frames,1)
    speed=4./z
    truth=torch.stack((speed.mean((1,2)),speed.std((1,2)),label.float()),1)
    data=paired.compress(stack,truth)
    vel=torch.stack(velocity,1).flip(1)
    data["velocity"]=vel[:,:,:,paired.SITES[:,0],paired.SITES[:,1]]
    if not torch.isfinite(stack).all()or stack.abs().max()>80.:
        raise ValueError("acoustic stability")
    if not data["velocity"].isfinite().all():raise ValueError("velocity")
    return data

def main(root,slot,batches=96,batch=512,n=200,offset=0):
    torch.set_num_threads(1)
    target=root/"transport"
    target.mkdir(exist_ok=True)
    t0=time.monotonic()
    for i in range(offset,offset+batches):
        f=target/f"s{slot:02}.{i:04}.npz"
        if f.exists():continue
        seed=6515000+8*i+slot
        data=rollout(n,batch,seed,i==offset)
        tmp=f.with_suffix(".tmp")
        with tmp.open("wb")as fp:
            row={a:v.cpu().numpy()for a,v in data.items()}
            np.savez(fp,**row,n=n,seed=seed)
        tmp.replace(f)
        if (i+1)%8==0 or i==offset:
            print(slot,i,n,round(time.monotonic()-t0,2),row["x"].std(),row["y"].std(),flush=True)
    print("TVD COMPLETE",slot,flush=True)
if __name__=="__main__":main(Path(sys.argv[1]),*map(int,sys.argv[2:]))
