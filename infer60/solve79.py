"""Two additional hidden-state panels defined in RESERVE79.md."""
import sys,torch,numpy as np
from pathlib import Path
from . import layout74 as l
from .registry import SLOTS,ar,save,table,checked
from .holdout70 import ROLES
from reach53.budget import configure

N=160
B=18
T=84
NAMES=("ZK","Cattaneo")
ROOT="checks79b"
BASE=79523000
WIDTH=(2.7,5.5,10.5)
INTERVAL=((.37,1.35,3.75),(.25,.8,1.75))
D=torch.double
FFT=torch.fft.fft2
INV=torch.fft.ifft2


def rng(i,k):return BASE+100*k+i


def initial(i,k,dev):
    gen=torch.Generator(device=dev).manual_seed(rng(i,k))
    u=lambda *shape:torch.rand(*shape,dtype=D,device=dev,generator=gen)
    vec=lambda x:torch.as_tensor(x,dtype=D,device=dev)
    f=torch.fft.fftfreq(N,1./N,dtype=D,device=dev)
    rad=torch.hypot(f[None],f[:,None])
    sm=vec(WIDTH).repeat_interleave(6)[:,None,None]
    dt=vec(INTERVAL[k]).repeat_interleave(2).repeat(3)[:,None,None]
    angle=2*torch.pi*u(B,1,1)
    stretch=1.+1.5*u(B,1,1)
    dot=angle.cos()*f[:,None]+angle.sin()*f[None,:]
    side=angle.sin()*f[:,None]-angle.cos()*f[None,:]
    rho=torch.hypot(dot,side*stretch)
    width=.28+.27*u(B,1,1)
    shape=(-.5*((rho/sm-1)/width).square()).exp()*((rad>0.)&(rad<=25.))
    def field():
        z=torch.randn(B,N,N,device=dev,generator=gen,dtype=D)
        x=INV(FFT(z)*shape).real
        return FFT(x/x.square().mean((-1,-2),True).sqrt())*((rad>0.)&(rad<=25.))
    x=field()
    if k==0:
        axis=2.*torch.pi*u(B,1,1)
        a=.35+2.45*u(B,1,1)
        proj=axis.cos()*f[:,None]+axis.sin()*f[None,:]
        phase=(2.*torch.pi/N)**3*proj*rad.square()*dt*a
        return x,phase
    y=field()
    c=.45+1.8*u(B,1,1)
    gamma=.015*(.23/.015)**u(B,1,1)
    return x,y,(2.*torch.pi/N)*c*rad,gamma,dt


def energy(*parts):return sum(t.abs().square().sum((-1,-2))for t in parts)


def zk(args):
    f,phi=args
    step=phi.cos()+1j*phi.sin()
    z=f
    base=energy(f)
    values=[INV(f).real]
    drift,rel=[],[]
    for tick in range(1,T+1):
        z=z*step
        w=f*torch.exp((1j*tick)*phi)
        drift.append((energy(z)/base-1.).abs())
        rel.append((energy(z-w)/base).sqrt())
        r=INV(w)
        assert r.imag.abs().max()<1.e-11
        values.append(r.real)
    return torch.stack(values,1),torch.stack(drift).amax(0),torch.stack(rel).amax(0)


def cattaneo(args):
    x,y,w,gamma,dt=args
    # Coordinates are (T, T_t/w) for each nonzero Fourier mode.
    H=torch.stack((w*0.,w,-w,-gamma+0.*w),-1).unflatten(-1,(2,2))*dt[...,None,None]
    trans=accurate_exp(H).to(x.dtype)
    state=torch.stack((x,y),-1)[...,None]
    start=energy(x,y)
    previous=start
    half=gamma*.5
    s=(half.square()-w.square()).to(x.dtype).sqrt()
    out=[INV(x).real]
    drift,rel=[],[]
    for tick in range(1,T+1):
        state=trans@state
        a,b=state[...,0].unbind(-1)
        time=tick*dt
        p=torch.exp(time*(s-half))
        m=torch.exp(-time*(s+half))
        # sinh(s*t)/s has the continuous value t at critical damping.
        q=torch.where(s.abs()>1.e-10,.5*(p-m)/s,time*torch.exp(-time*half))
        z=.5*(p+m)*x+q*(half*x+w*y)
        now=energy(a,b)
        drift.append((now-previous).clamp_min(0.)/start)
        rel.append((energy(a-z)/energy(z)).sqrt())
        previous=now
        r=INV(z)
        assert r.imag.abs().max()<1.e-10
        out.append(r.real)
    return torch.stack(out,1),torch.stack(drift).amax(0),torch.stack(rel).amax(0)


def accurate_exp(matrix):
    # Independent reference for the repeated step on the same modes.
    # With infinity norm <=1/4, Taylor's remainder after degree 18
    # is below exp(1/4) * (1/4)**19 / 19!. Uniformly scale, then square.
    norm=matrix.abs().sum(-1).max().item()
    power=max(0,int(np.ceil(np.log2(4.*norm))))
    z=matrix/(2**power)
    eye=torch.eye(matrix.size(-1),device=z.device,dtype=z.dtype)
    out=eye.expand_as(z)
    for k in range(18,0,-1):
        out=eye+(z@out)/k
    for _ in range(power):out=out@out
    return out


def root(home,n):
    assert n==1
    return home/ROOT/str(n)


def accepted(r):
    return max(r["drift"],r["mass"],r["rel"])<1.e-9


def path(home,n,i,p,g,k):return root(home,n)/str(i)/f"{p}_{g}_{k}.npz"


@torch.no_grad()
def run(home,i,n):
    configure()
    assert i in SLOTS and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    for k,p in enumerate(NAMES):
        args=initial(i,k,"cuda")
        z,drift,rel=(zk if k==0 else cattaneo)(args)
        assert z.isfinite().all()and z.shape==(B,T+1,N,N)
        mass=(z.mean((-1,-2))-z[:,0].mean((-1,-2))[:,None]).abs().amax(1)
        rows=[dict(system=p,slot=i,case=j,seed=rng(i,k),substeps=1,
                   width=WIDTH[j//6],interval=INTERVAL[k][j//2%3],
                   drift=float(drift[j]),mass=float(mass[j]),rel=float(rel[j]))for j in range(B)]
        files={}
        if all(map(accepted,rows)):
            crop=z[:,:,16:144,16:144].float()
            for g in l.GAPS:
                vals=l.read(crop,g)
                files[str(g)]={r:save(path(home,n,i,p,g,r),v=vals[r].cpu().numpy())for r in ROLES}
        ar.put(root(home,n)/str(i)/(p+".json"),dict(audit=rows,files=files))
        print("complete",i,p,float(drift.max()),float(mass.max()),float(rel.max()),flush=True)
    print("end",i,flush=True)


def collect(home,n):
    out=[]
    docs={}
    for k,p in enumerate(NAMES):
        batch=[]
        for i in SLOTS:
            doc=ar.get(root(home,n)/str(i)/(p+".json"))
            assert len(doc["audit"])==B
            for j,r in enumerate(doc["audit"]):
                assert (r["system"],r["slot"],r["case"],r["seed"])==(p,i,j,rng(i,k))
                out.append(r)
            batch.append(doc)
        good=all(accepted(r)for doc in batch for r in doc["audit"])
        if good:
            for i,doc in enumerate(batch):
                for g in l.GAPS:
                    for role in ROLES:assert ar.stamp(path(home,n,i,p,g,role))==doc["files"][str(g)][role]
        docs[p]=dict(passed=good,books=batch)
        print(p,good,*[max(v[t]for doc in batch for v in doc["audit"])for t in ("drift","mass","rel")])
    folder=root(home,n)
    f=folder/"numerics.csv"
    table(f,out)
    inv=folder/"inventory.json"
    ar.put(inv,dict(n=n,summary=docs,audit=ar.stamp(f),geometry=ar.stamp(Path(l.__file__)),
                   solver=ar.stamp(Path(__file__))))
    print("inventory",n,ar.stamp(inv),flush=True)


def inputs(home,n,key):
    doc=checked(root(home,n)/"inventory.json",key)
    assert doc["n"]==n and doc["solver"]==ar.stamp(Path(__file__))
    assert doc["geometry"]==ar.stamp(Path(l.__file__))
    assert doc["audit"]==ar.stamp(root(home,n)/"numerics.csv")
    assert all(doc["summary"][p]["passed"]for p in NAMES)
    return doc


def fetch(home,book,p,g,role):
    assert p in NAMES and g in l.GAPS and role in ROLES
    return np.concatenate([ar.load(path(home,book["n"],i,p,g,role),v["files"][str(g)][role])["v"]
        for i,v in enumerate(book["summary"][p]["books"])])


if __name__=="__main__":
    job,slot,path0,count=sys.argv[1:]
    if slot=="collect":collect(Path(path0),int(count))
    else:run(Path(path0),int(slot),int(count))
