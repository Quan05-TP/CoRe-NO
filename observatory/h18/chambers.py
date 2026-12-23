"""Independent random planar partitions and acoustic scattering.

Construct a random connected network of rooms, remove extra walls with
low probability, and randomize the impedance and opening geometry. The
sound speed comes from the same nondimensional bulk modulus as H15.
"""
import sys,math,time
from pathlib import Path
import numpy as np
import torch
from ..h15 import riemann,contrast
from ..h17 import cavity
from . import sequence

BASE=18140700
NSTEPS=48
BATCH=384

def tree(m,rng,loops):
    # Edges are (orientation, separator, segment).
    edges=[(a,i,j)for a in range(2)for i in range(1,m) for j in range(m)]
    parent=list(range(m*m))
    def root(x):
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    keep=[]
    for p in rng.permutation(len(edges)):
        a,i,j=edges[p]
        u,v=(i*m+j,m)if a==0 else (j*m+i,1)
        l,r=root(u),root(u-v)
        if l!=r:parent[l]=r
        elif rng.random()>=loops:keep.append((a,i,j))
    return keep


def masks(batch,n,seed):
    rng=np.random.default_rng(seed)
    out=np.zeros((batch,n,n),bool)
    for sample in out:
        m=int(rng.integers(3,10))
        edge=np.arange(m+1,dtype=np.float64)
        edge[1:-1]+=rng.uniform(-.10,.10,size=m-1)
        edge=np.rint(edge*n/m).astype(int)
        thick=max(1,round(rng.uniform(.004,.014)*n))
        for a,i,j in tree(m,rng,rng.choice([0.,0.,.08,.20])):
            dest=sample.T if a else sample
            dest[edge[i]-thick:edge[i]+thick,max(0,edge[j]-thick):edge[j+1]+thick]=True
    return out

def porous(batch,n,seed):
    """Carve orthogonal channels in a random cell tiling.

    Use randomized Kruskal connectivity and add cycles, independent of
    the depth-first generator of the actual maze. Jitter corridor width.
    """
    rng=np.random.default_rng(seed)
    mask=np.ones((batch,n,n),bool)
    for sample in mask:
        m=int(rng.integers(3,10))
        closed=set(tree(m,rng,rng.choice([0.,0.,.10,.22])))
        unit=n/(2*m+1)
        r=.5*unit*rng.uniform(.90,1.36)
        x=(1.5+2.*np.arange(m))*unit
        a,b=np.rint(x-r).astype(int),np.rint(x+r).astype(int)
        for i in range(m):
            for j in range(m):
                sample[a[i]:b[i],a[j]:b[j]]=False
                if i and (0,i,j)not in closed:
                    sample[b[i-1]:a[i],a[j]:b[j]]=False
                if j and (1,j,i)not in closed:
                    sample[a[i]:b[i],b[j-1]:a[j]]=False
        sample[a[0]:b[0],:a[0]]=False
        sample[a[-1]:b[-1],b[-1]:]=False
    return mask

def geometry(n,batch,seed,device="cuda",thick=False):
    gen=torch.Generator(device=device).manual_seed(seed)
    count=batch//2
    x,d,kind=contrast.domain(batch-count,n,device,gen)
    def u(a,b):return a+(b-a)*torch.rand((count,1,1),generator=gen,device=device)
    wall=torch.as_tensor((porous if thick else masks)(count,n,seed),device=device)
    lo=u(.95,4.75)
    hi=u(8.5,14.3).exp()
    if thick:lo=u(2.35,3.8);hi=u(11.5,14.7).exp()
    rho=torch.where(wall,hi,lo)
    p=torch.zeros_like(rho)
    axis=(torch.arange(n,device=device)+.5)*2/n-1
    cutoff=1+torch.randint(5,(count,1,1),device=device,generator=gen)
    ids=torch.multinomial((~wall).flatten(1).float(),5,replacement=True,generator=gen)
    for j in range(5):
        i=ids[:,j,None,None]
        r=torch.sqrt((axis[:,None]-axis[i//n]).square()+(axis-axis[i%n]).square())
        if thick:
            s=(r-u(.008,.061))/u(.010,.029)
            p+=((s.abs()<=1.)&(j<cutoff))*(u(2.7,5.4)+torch.cos(math.pi*s))
        else:
            s=(r-u(.016,.13))/u(.024,.102)
            p+=u(.45,2.7)*((s.abs()<=1.)&(j<cutoff))*(1.+torch.cos(math.pi*s))
    p.masked_fill_(wall,0.)
    return torch.cat([x,p]),torch.cat([d,rho]),torch.cat([kind,kind.new_full((count,),2)])


def config(slot,b):
    n=(160,180,200,220,240,260)[(slot+b//4)%6]
    final=(36,45,48,50,50,52,56,65)[(slot+3*b)%8]
    cadence=2./101*(.91+((slot*31+b*7)%19)*.01)
    return n,final,cadence

def run(n,bs,seed,cut,delta,check=False,thick=False):
    import cupy as cp
    p,rho,kind=geometry(n,bs,seed,thick=thick)
    z=2*rho.sqrt()
    q,u,v,w,o=[torch.zeros_like(p)for _ in range(5)]
    tensors=(p,q,z,u,v,w,o)
    data={x.data_ptr():cp.from_dlpack(x)for x in tensors}
    kernels=[cp.RawKernel(prefix+riemann._SWEEP,"sweep")for prefix in ("#define REFLECT_X 1\n","")]
    stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream or 0)
    nsub=math.ceil(n*delta*math.sqrt(math.e)/.83)
    dt=n*delta/(2*nsub)
    count=(bs-bs//2)*n*n
    size=p.numel()
    def step(x,y,s,r,dim):
        keys=tuple(data[a.data_ptr()].reshape(-1)for a in (x,y,z,s,r))
        for i,(start,end)in enumerate(((0,count),(count,size))):
            args=tuple(a[start:end] for a in keys)
            kernels[i]((((end-start)+255)//256,),(256,),args+(np.int32(n),np.int32(end-start),
                   np.int32(n if dim==1 else 1),np.float32(dt)),stream=stream)
            if check and j<2:
                a=slice(start//(n*n),end//(n*n))
                X,Y=riemann.reference(x[a],y[a],z[a],dim,dt,i==0)
                torch.testing.assert_close(X,s[a],atol=.00008,rtol=.0001)
                torch.testing.assert_close(Y,r[a],atol=.00008,rtol=.0001)


    frames={}
    for j in range((cut+3)*nsub):
        if j%2:
            step(p,w,q,o,2)
            step(q,u,p,v,1)
        else:
            step(p,u,q,v,1)
            step(q,w,p,o,2)
        u,v=v,u
        w,o=o,w
        if (j+1)%nsub==0:
            k=cut-(j+1)//nsub
            if k in sequence.REQUIRED:
                frames[k]=p.view(bs,20,n//20,20,n//20).mean((2,4))
    if not torch.isfinite(p).all()or p.abs().max()>180.:raise ValueError("amplitude")
    speed=4./z
    par=torch.stack((speed.mean((1,2)),speed.std((1,2)),kind.float()),1)
    return sequence.pair(frames),par.repeat_interleave(2,0).cpu().numpy()

def simulate(root,slot,count=NSTEPS,bs=BATCH):
    torch.set_num_threads(1)
    dest=root/"chambers"
    dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for i in range(count):
        f=dest/f"s{slot:02d}.{i:04d}.npz"
        if f.exists():continue
        seed=BASE+8*i+slot
        n,cut,interval=config(slot,i)
        thick=(slot+5*i)%8<6
        d,par=run(n,bs,seed,cut,interval,i<2,thick)
        cavity.save(d,f,params=par,seed=seed,n=n,cadence=interval,cut=cut,thick=thick)
        if i%5==0 or i==count-1:
            print(slot,i,seed,n,round(time.monotonic()-start,2),float(d["y"].std()),flush=True)
    print("CHAMBERS COMPLETE",slot,flush=True)
if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
