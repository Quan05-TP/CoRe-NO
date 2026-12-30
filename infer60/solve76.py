"""Two additional hidden-state panels defined in RESERVE76.md."""
import sys,torch,numpy as np
from pathlib import Path
from . import layout74 as l
from .registry import SLOTS,ar,save,table,checked
from .holdout70 import ROLES
from reach53.budget import configure

N=160
B=18
T=84
NAMES=("Internal","Exchange")
ROOT="checks76b"
BASE=76403100
WIDTH=(2.7,5.5,10.5)
INTERVAL=((.19,.58,1.32),(.09,.34,.88))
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
    shape=(-.5*((rad/sm-1)/.4).square()).exp()*((rad>0.)&(rad<=25.))
    def field(value):
        z=torch.randn(B,N,N,device=dev,generator=gen,dtype=D)
        x=INV(FFT(z)*shape).real
        return value*x/x.square().mean((-1,-2),True).sqrt()
    x,y=field(1.),field(1.)
    if k==0:
        N0=.8+.7*u(B,1,1)
        F=.06+.24*u(B,1,1)
        horizontal=u(B,1,1)<.5
        p,q=f[:,None]**2,f[None,:]**2
        a=torch.where(horizontal,p,q)
        b=torch.where(horizontal,q,p)
        omega=((N0**2*a+F**2*b)/(p+q).clamp_min(1.)).sqrt()
        return x,y,omega,dt
    def logu(a,b):return a*(b/a)**u(B,1,1)
    left,right,c=logu(.08,.5),logu(.5,1.8),logu(.015,.35)
    return x,y,left,right,c,dt,(2.*torch.pi/N)**2*rad.square()


def energy(q,p,w):
    return ((q.abs().square()+p.abs().square())*w.square()).sum((-1,-2))


def internal(args):
    x,y,w,dt=args
    f,b=FFT(x),FFT(y)
    start=energy(f,b,w)
    drift=[]
    err=[]
    fields=[x]
    angle=w*dt
    co,si=angle.cos(),angle.sin()
    q,p=f,b
    for tick in range(1,T+1):
        z=f*(angle*tick).cos()+b*(angle*tick).sin()
        q,p=co*q+si*p,co*p-si*q
        drift.append((energy(q,p,w)/start-1.).abs())
        err.append(((q-z).abs().square().sum((-1,-2))/z.abs().square().sum((-1,-2))).sqrt())
        val=INV(z)
        assert val.imag.abs().amax()<1.e-11
        fields.append(val.real)
    return torch.stack(fields,1),torch.stack(drift).amax(0),torch.stack(err).amax(0)


def accurate_exp(matrix):
    # Independent reference for the repeated step on the same modes.
    # With infinity norm <=1/4, Taylor's remainder after degree 18
    # is below exp(1/4) * (1/4)**19 / 19!. Uniformly scale, then square.
    norm=matrix.abs().sum(-1).max().item()
    power=max(0,int(np.ceil(np.log2(4.*norm))))
    z=matrix/(2**power)
    eye=torch.eye(2,device=z.device,dtype=z.dtype)
    out=eye.expand_as(z)
    for k in range(18,0,-1):
        out=eye+(z@out)/k
    for _ in range(power):out=out@out
    return out


def exchange(args):
    x,y,k1,k2,c,dt,r2=args
    # Half of the trace, diagonal difference, and eigengap of the
    # dissipative generator per observation step.
    l1=-(k1*r2+c)*dt
    l2=-(k2*r2+c)*dt
    off=c*dt+torch.zeros_like(l1)
    a=(l1+l2)/2.
    b=(l1-l2)/2.
    gap=torch.hypot(b,off)
    f,p=FFT(x),FFT(y)
    high=.5*(f+(b*f+off*p)/gap)
    low=f-high
    initial=(f.abs().square()+p.abs().square()).sum((-1,-2))
    matrix=torch.stack([l1,off,off,l2],-1).unflatten(-1,(2,2))
    step=accurate_exp(matrix).to(f.dtype)
    state=torch.stack([f,p],-1)[...,None]
    eps,drift,mass=[],[],[]
    traces=[x]
    mean0=(x+y).mean((-1,-2))
    prev=initial
    for t in range(1,T+1):
        state=step@state
        ref,other=state[...,0].unbind(-1)
        z=high*((a+gap)*t).exp()+low*((a-gap)*t).exp()
        eps.append(((ref-z).abs().square().sum((-1,-2))/z.abs().square().sum((-1,-2))).sqrt())
        curr=(ref.abs().square()+other.abs().square()).sum((-1,-2))
        drift.append((curr-prev).clamp_min(0.)/initial)
        mass.append(((ref[:,0,0]+other[:,0,0])/(N*N)-mean0).abs())
        prev=curr
        actual=INV(z)
        assert actual.imag.abs().amax()<1.e-11
        traces.append(actual.real)
    assert torch.stack(mass).max()<1.e-9
    return torch.stack(traces,1),torch.stack(drift).amax(0),torch.stack(eps).amax(0)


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
        z,drift,rel=(internal if k==0 else exchange)(args)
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
