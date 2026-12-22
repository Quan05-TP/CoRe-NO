"""Independent numerical shock-capturing prior with longitudinal and oblique waves.

For equal media the centered parts of the upwind predictor are identical
to the acoustic staggered flux. Alternate the direction order or average
both orders in the same time step, measuring sensitivity to split phase.
Use new source draws matched in order and spacing, without target labels.
"""
import math,time,sys
from pathlib import Path
import torch,numpy as np
from observatory.h15 import riemann,waves,pack
from .cases import PLANS

def geometry(n,batch,seed,device):
    gen=torch.Generator(device=device).manual_seed(seed)
    p,rho,tag=waves.init(batch,n,device,gen)
    # Make the interface more diverse using a correlated random medium.
    def u(a,b):return a+(b-a)*torch.rand((batch,1,1),generator=gen,device=device)
    q=torch.randn((batch,1,16,16),generator=gen,device=device)
    delta=torch.nn.functional.interpolate(q,size=(n,n),mode="bicubic",align_corners=False)[:,0]
    val=u(-.02,.055)
    rho=torch.where(rho>7.,rho,(rho+val*delta).clamp(.4,7.5))
    return p,rho,tag

def rollout(n,batch,seed,check=False,average=True):
    import cupy as cp
    p,rho,label=geometry(n,batch,seed,"cuda")
    z=2*rho.sqrt()
    q,u,w=torch.empty_like(p),torch.zeros_like(p),torch.zeros_like(p)
    v,o,s,t=torch.empty_like(p),torch.empty_like(p),torch.empty_like(p),torch.empty_like(p)
    r=torch.empty_like(p)
    fn=cp.RawKernel(riemann._SWEEP,"sweep")
    channel={a.data_ptr():cp.from_dlpack(a)for a in (p,u,w,z,q,v,o,s,t,r)}
    stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream or 0)
    nsub=math.ceil(n/101*2*math.sqrt(math.e)/.86)
    dt=n/(101*nsub)
    def step(a,b,c,d,dim):
        args=tuple(channel[h.data_ptr()]for h in (a,b,z,c,d))
        fn(((p.numel()+255)//256,),(256,),args+(np.int32(n),np.int32(p.numel()),
               np.int32(n if dim==1 else 1),np.float32(dt)),stream=stream)
    def path(a,u,w,rev=False):
        # Out-of-place reference for the first step in both sweep orders.
        if rev:
            b,ww=riemann.reference(a,w,z,2,dt)
            c,uu=riemann.reference(b,u,z,1,dt)
        else:
            b,uu=riemann.reference(a,u,z,1,dt)
            c,ww=riemann.reference(b,w,z,2,dt)
        return c,uu,ww
    frames={}
    def pool(a):
        return a.reshape(batch,20,n//20,20,n//20).mean((2,4))
    want={50+int(t)for name in PLANS for t in pack.layout(name)[:,2]}|{51,52}
    if check:
        ref=path(p,u,w)
        if average:ref=tuple(.5*(a+b)for a,b in zip(ref,path(p,u,w,True)))
    for j in range(52*nsub):
        if average:
            step(p,u,q,v,1)
            step(q,w,s,o,2)
            step(p,w,q,t,2)
            step(q,u,p,r,1)
            p.add_(s).mul_(.5)
            v.add_(r).mul_(.5)
            o.add_(t).mul_(.5)
        elif j%2:
            step(p,w,q,o,2)
            step(q,u,p,v,1)
        else:
            step(p,u,q,v,1)
            step(q,w,p,o,2)
        u,v=v,u
        w,o=o,w
        if check and j==0:
            for a,b in zip((p,u,w),ref):
                torch.testing.assert_close(a,b,rtol=2.e-5,atol=1.e-5)
        if (j+1)%nsub==0 and (j+1)//nsub in want:
            frames[(j+1)//nsub]=pool(p)
    stack=torch.stack(list(frames.values()),1)
    if not torch.isfinite(stack).all()or stack.abs().max()>90.:raise ValueError("stability")
    outputs={}
    for name in PLANS:
        a,b,t,_=pack.layout(name).T
        ids=[list(frames).index(50+int(h))for h in t]
        outputs[name]=stack[:,ids,a,b]
    outputs["y"]=(frames[52]-frames[51])[:,8:12,8:12].flatten(1)
    speed=4/z
    outputs["parameters"]=torch.stack([speed.mean((1,2)),speed.std((1,2)),label.float()],1)
    return outputs

def simulate(root,slot,count=48,bs=256):
    torch.set_num_threads(1)
    target=root/"scatter"
    target.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for i in range(count):
        f=target/f"s{slot:02d}.{i:04d}.npz"
        if f.exists():continue
        seed=26002400+8*i+slot
        avg=(slot+i)%3!=2
        n=(180,200,240,260)[(slot+i//4)%4]
        data=rollout(n,bs,seed,check=i<2,average=avg)
        with f.with_suffix(".pending").open("wb")as fp:
            row={k:v.cpu().numpy()for k,v in data.items()}
            np.savez(fp,**row,n=n,seed=seed,average=avg)
        f.with_suffix(".pending").replace(f)
        if i%4==0 or i==count-1:
            print("WAVE",slot,i,round(time.monotonic()-start,2),row["y"].std(),flush=True)
    print("SCATTER COMPLETE",slot,flush=True)

if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
