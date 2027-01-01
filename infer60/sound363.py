"""Unpaired wave system identification. A dimensionless, hand-adjoint staggered solver."""
import math,sys,zipfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .registry import ar,save,table
from .linear348 import resize,reduce,load,warm,spec,SPLIT,STAMP
from .report69 import archive
from .mesh303 import tick
ROOT="sound363a"
# Time samples after nearest-neighbor reduction, at the end of each solver step.
TIMES=tuple((j*334)//128 for j in range(128))
STEPS=TIMES[-1]+1
class Wave:
    """Store split pressure components and scaled momentum. Grid 128x128, PML width 2."""
    def __init__(self,dtype=torch.float32,steps=STEPS):
        d=dict(device="cuda",dtype=dtype)
        f=torch.fft.fftfreq(128,**d)*2*math.pi
        k=torch.stack(torch.meshgrid(f,f,indexing="ij"))
        self.weights=torch.sinc(.3*k.norm(dim=0)/(2*math.pi))
        self.g=(1j*k*torch.exp(.5j*k)*self.weights)[None,:,:,:65].contiguous()
        self.h=(-self.g.conj()).contiguous()
        b=.42+.50*f.cos()+.08*(2*f).cos()
        self.smooth=(b[:,None]*b[None,:])[:,:65]
        self.steps=steps
        self.index={j:i for i,j in enumerate(TIMES)if j<steps}
        def absorb(offset):
            j=torch.arange(128,**d)
            r=torch.maximum(2-j-offset,j-125+offset).relu()*.5
            p=(-.3*r.pow(4)).exp()
            return torch.stack(torch.meshgrid(p,p,indexing="ij"))[None]
        self.ap=absorb(0.)
        self.av=absorb(.5)
        self.bp=self.ap.square()
        self.bv=self.av.square()
    def fourier(self,x,weight):
        return torch.fft.irfft2(torch.fft.rfft2(x)*weight,s=(128,128))
    def grad(self,p):
        return self.fourier(p,self.g)
    def div(self,v):
        return self.fourier(v,self.h)
    def forward(self,x,alpha,tape=False):
        n=x.shape[0]
        assert x.shape==(n,4096)and alpha.shape[-2:]==(128,128)
        p=self.fourier(F.pad(x.reshape(n,1,64,64),(32,32,0,64)),self.smooth)
        w=p.expand(-1,2,-1,-1)*.5
        v=self.grad(p)*.5
        r=x.new_empty((n,len(self.index),128))
        history=x.new_empty((self.steps,n,2,128,128))if tape else None
        for j in range(self.steps):
            v=self.bv*v-self.av*self.grad(p)
            d=self.ap*self.div(v)
            if tape:history[j].copy_(d)
            w=self.bp*w-alpha*d
            p=w.sum(1,keepdim=True)
            if j in self.index:r[:,self.index[j]].copy_(p[:,0,2,:])
        return r.flatten(1),history
    def adjoint(self,y,alpha,history=None):
        n=len(y)
        assert alpha.shape==(1,1,128,128)
        y=y.reshape(n,len(self.index),128)
        w=y.new_zeros((n,2,128,128))
        v=torch.zeros_like(w)
        a=torch.zeros_like(alpha)
        for j in reversed(range(self.steps)):
            if j in self.index:w[:,:,2,:].add_(y[:,self.index[j],None,:])
            if history is not None:a.sub_((w*history[j]).sum((0,1),keepdim=True))
            v=v+self.grad(alpha*self.ap*w)
            w=self.bp*w+self.div(self.av*v).sum(1,keepdim=True)
            v=self.bv*v
        p=(w-self.div(v)).sum(1,keepdim=True)*.5
        x=self.fourier(p,self.smooth)[:,0,:64,32:96].reshape(n,-1)
        return x,a

def coefficient(c):
    return (c*(.3/4000))**2
def training(home,m):
    # Source images in the calibration block are neither retained nor used.
    y=load(home,m,"train","x")
    assert y.shape==(9000,16384)
    return y[3000:].clone()
def exemplars(home,m):
    # Read the permitted prefix only, with a digest over the entire archived object.
    path=home/SPLIT/"split.json"
    assert ar.stamp(path)==STAMP
    info=ar.get(path)["inputs"][f"y{(m+1)%3}_train"]
    f=path.parent/(info["name"]+".npz")
    assert info["medium"]==(m+1)%3 and ar.stamp(f)==info["sha"]
    with zipfile.ZipFile(f)as z,z.open("data.npy")as a:
        assert np.lib.format.read_magic(a)==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(a)
        assert shape==(9000,128,128) and not fortran and dtype==np.float32
        arr=np.frombuffer(a.read(3000*16384*4),dtype=dtype).copy().reshape(3000,16384)
    v=torch.from_numpy(arr).cuda()
    return reduce(v,resize(dtype=v.dtype))
def subspace(y,threshold=2.e-5):
    z=y.double()
    l,Q=spec(z@z.T)
    ids=torch.nonzero(l>l[-1]*threshold**2).flatten().flip(0)[:4096]
    U=(Q[:,ids].T@z)/l[ids,None].sqrt()
    orth=(U@U.T-torch.eye(len(U),device=y.device)).abs().max().item()
    assert orth<5.e-5
    return U.float().contiguous(),(l[ids]/l[-1]).sqrt(),orth
def pilot(root,home,i):
    torch.manual_seed(23751+i)
    t=warm()
    if i<3:
        z=training(home,i)
        U,ev,gap=subspace(z)
        f=root/f"sub{i}.npz"
        tag=save(f,base=U.cpu().numpy(),values=ev.cpu().numpy())
        data=dict(path=f.name,sha=tag,m=i,maxgap=gap,ranks=[int((ev>q).sum())for q in (.03,.01,.003,.001,.0001,.00002)])
        print(data,flush=True)
    elif i<6:
        m=i-3
        # No labeled new-medium source enters this operator comparison.
        z=training(home,m)
        x=exemplars(home,m)
        y=x[:16]
        wave=Wave()
        U,ev,gap=subspace(z)
        rows=[]
        for c in (1500,1800,2100,2400,2700,3000,3300,3600,3900):
            a=coefficient(torch.full((1,1,128,128),float(c),device="cuda"))
            tic=tick()
            r,tape=wave.forward(y,a,True)
            t1=tick()
            res=r-(r@U.T)@U
            _,dc=wave.adjoint(res,a,tape)
            del tape
            t2=tick()
            # Compare physical span alignment, not just total received energy.
            rows.append(dict(m=m,c=c,error=res.norm().item()/r.norm().item(),energy=r.norm().item()/y.norm().item(),
                        gradient=dc.norm().item(),forward=t1-tic,backward=t2-t1))
        print(m,[(v["c"],round(v["error"],4))for v in rows],flush=True)
        data=dict(rows=rows)
    else:
        steps=(31,STEPS)[i-6]
        op=Wave(torch.float64,steps)
        x=torch.randn(3,4096,device="cuda",dtype=torch.float64)
        v=F.interpolate(torch.randn(1,1,9,9,device="cuda",dtype=x.dtype),size=(128,128),mode="bicubic",align_corners=False)
        a=.02+.035*v.sigmoid()
        b=F.interpolate(torch.randn_like(v[:,:,:14,:14]),size=(128,128),mode="bilinear",align_corners=False)
        r,tape=op.forward(x,a,True)
        y=torch.randn_like(r)
        dx,da=op.adjoint(y,a,tape)
        inner=(r*y).sum()
        adj=((dx*x).sum()-inner).abs()/inner.abs().clamp_min(1.)
        h=1.e-7
        fd=((op.forward(x,a+h*b)[0]-op.forward(x,a-h*b)[0])*y).sum()/(2*h)
        grad=((da*b).sum()-fd).abs()/fd.abs().clamp_min(1.)
        assert adj<1.e-9 and grad<1.e-5,(adj,grad)
        data=dict(steps=steps,adjoint=float(adj),gradient=float(grad),fd=float(fd),inner=float(inner))
        print(data,flush=True)
    ar.put(root/f"p{i}.json",dict(data,seconds=tick()-t))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    tasks=[ar.get(root/f"p{i}.json")for i in range(8)]
    for row in tasks[:3]:
        assert ar.stamp(root/row["path"])==row["sha"]
        print("subspace",row["m"],row["ranks"])
    for row in tasks[3:6]:
        r=row["rows"]
        j=min(r,key=lambda v:v["error"])
        print("pilot",j["m"],j["c"],j["error"],j["forward"],j["backward"])
    table(root/"constant.csv",[j for row in tasks[3:6]for j in row["rows"]])
    ar.put(root/"sealed.json",dict(bases=tasks[:3],checks=tasks[6:],constant=ar.stamp(root/"constant.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["constant.csv","sealed.json"],"pack363_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:pilot(root,home,int(job))
