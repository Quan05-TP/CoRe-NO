"""Random passage layouts, rotated obstructions and distributed interfaces.

Unknown impedance field. Generate new environments independently of
the test solvers. Only exterior scalars and clean simulated labels
are placed into training batches, never material or speed labels.
"""
from pathlib import Path
import sys,time,math
import torch,numpy as np
from observatory.h15 import contrast,riemann
from . import cavity

def channels(n,batch,gen,device):
    def u(a=0.,b=1.):return a+(b-a)*torch.rand((batch,1,1),device=device,generator=gen)
    def choose(k):return torch.randint(k,(batch,1,1),device=device,generator=gen)
    x=(torch.arange(n,device=device)+.5)*2/n-1
    a=x[None,:,None]
    b=x[None,None,:]
    medium=u(1.,5.)
    hard=u(5.,10.).exp()
    passages=torch.zeros((batch,n,n),device=device,dtype=torch.bool)
    # Slabs stop short of a wall or have a slit. Sample one or two
    # principal directions. Do not use a template from any test maze.
    count=choose(8)+2
    tilt=u(-.075,.075)
    for j in range(9):
        horiz=choose(2).bool()
        xx=torch.where(horiz,a,b)
        zz=torch.where(horiz,b,a)
        offset=-.84+1.68*(j+u(.07,.93))/count
        lo=u(-.9,.25)
        hi=(lo+u(.42,1.75)).clamp_max(1.)
        gap=u(-.96,.96)
        wall=((xx-offset-tilt*zz).abs()<u(.015,.075))&(zz>lo)&(zz<hi)&((zz-gap).abs()>u(.06,.18))
        passages|=wall&(j<count)
    rho=torch.where(passages,hard,medium)
    p=torch.zeros_like(rho)
    count=1+choose(6)
    # Use open locations as ring centers with inverse-CDF sampling.
    centers=torch.multinomial((~passages).float().flatten(1),6,replacement=True,generator=gen)
    for j in range(6):
        x0=x[centers[:,j]//n,None,None]
        z0=x[centers[:,j]%n,None,None]
        r=torch.sqrt((a-x0).square()+(b-z0).square())
        scale=u(.02,.08)
        d=(r-u(.022,.135))/scale
        p+=((d.abs()<=1.)&(j<count))*u(1.,5.)*(1.+torch.cos(math.pi*d))
    p.masked_fill_(passages,0.)
    return p,rho

def geometry(n,batch,seed,device="cuda"):
    gen=torch.Generator(device=device).manual_seed(seed)
    size=batch//3
    a,b=channels(n,size,gen,device)
    x,z,mode=contrast.domain(batch-size,n,device,gen)
    pressure=torch.cat((x,a))
    rho=torch.cat((z,b))
    label=torch.cat((mode,mode.new_full((size,),2)))
    return pressure.contiguous(),rho.contiguous(),label

def run(n,bs,seed,check):
    import cupy as cp
    p,rho,kind=geometry(n,bs,seed)
    channel={}
    z=2.*rho.sqrt()
    q,u,v,w,o=[torch.zeros_like(p)for _ in range(5)]
    for x in (p,q,z,u,v,w,o):channel[x.data_ptr()]=cp.from_dlpack(x)
    fn=cp.RawKernel("#define REFLECT_X 1\n"+riemann._SWEEP,"sweep")
    stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream or 0)
    # Perturb the interval and effective numerical phase in each batch.
    delta=2/101*(.94+((seed*7)%13)*.01)
    nsub=math.ceil(n*delta*math.sqrt(math.e)/.81)
    dt=n*delta/(2*nsub)
    def step(x,y,s,r,dim):
        args=tuple(channel[a.data_ptr()]for a in (x,y,z,s,r))
        fn(((p.numel()+255)//256,),(256,),args+(np.int32(n),np.int32(p.numel()),
                 np.int32(n if dim==1 else 1),np.float32(dt)),stream=stream)
        if check and j<2:
            X,Y=riemann.reference(x,y,z,dim,dt,True)
            torch.testing.assert_close(X,s,rtol=.00008,atol=.00005)
            torch.testing.assert_close(Y,r,rtol=.00008,atol=.00005)
    def pool(x):return x.reshape(bs,20,n//20,20,n//20).mean((2,4))
    frames={}
    for j in range(52*nsub):
        if j%2:
            step(p,w,q,o,2)
            step(q,u,p,v,1)
        else:
            step(p,u,q,v,1)
            step(q,w,p,o,2)
        u,v=v,u
        w,o=o,w
        if (j+1)%nsub==0:
            k=50-(j+1)//nsub
            if k in (24,16,8,4,3,2,1,0,-1,-2):frames[k]=pool(p)
    if not torch.isfinite(p).all()or p.abs().max()>150.:raise ValueError(("pressure",seed))
    out=cavity.summarize(frames)
    speed=4/z
    par=torch.stack((speed.mean((1,2)),speed.std((1,2)),kind.float()),1)
    return out,par.cpu().numpy(),delta

def simulate(root,slot,count=64,bs=384):
    dest=root/"corridor"
    dest.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    for i in range(count):
        f=dest/f"s{slot:02d}.{i:04d}.npz"
        if f.exists():continue
        seed=17150300+8*i+slot
        n=(160,180,200,220,240,260)[(slot+i//4)%6]
        d,par,interval=run(n,bs,seed,i<2)
        cavity.save(d,f,params=par,seed=seed,n=n,cadence=interval)
        if i%5==0 or i==count-1:
            print(slot,i,seed,n,round(time.monotonic()-start,2),float(d["y"].std()),flush=True)
    print("CORRIDOR COMPLETE",slot,flush=True)
if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
