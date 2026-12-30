"""Two held-out fluid evolutions defined in RESERVE75.md. Only check numerics."""
import sys,torch,numpy as np
from pathlib import Path
from . import layout74 as l
from .registry import SLOTS,ar,save,table,checked
from .holdout70 import ROLES
from reach53.budget import configure

N=160
B=18
T=84
NAMES=("Surface","Shear")
ROOT="checks75a"
BASE=75326901
WIDTH=(2.7,5.5,10.5)
INTERVAL=((.21,.72,1.48),(.18,.52,1.05))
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
    if k==0:
        x=field(.015)
        y=field(.015)
        depth=3.+9.*u(B,1,1)
        ratio=(np.log(.08)+np.log(50.)*u(B,1,1)).exp()
        r=rad*(2.*torch.pi/N)
        omega=((r+ratio*r**3)*torch.tanh(r*depth)).sqrt()
        return x,y,omega,dt
    state=field(1.)
    first=u(B,1,1)<.5
    phase=2.*torch.pi*u((T+4)//5,B,1,1)
    return state,first,phase,dt


def energy(q,p,w):
    return ((q.abs().square()+p.abs().square())*w.square()).sum((-1,-2))


def surface(args):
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


def shear(args,n):
    x,first,phase,dt=args
    dev=x.device
    f=torch.fft.fftfreq(N,1./(2*torch.pi),device=dev,dtype=D)
    # Half heat steps. At the one self-conjugate Fourier index the
    # odd spatial derivative must vanish on a real grid.
    damp=(-.11*dt/n*(f[None].square()+f[:,None].square())).exp()
    f=f.clone()
    f[N//2]=0.
    loc=(2*torch.pi/N)*torch.arange(N,device=dev,dtype=D)
    fields=[x]
    initial=x.square().mean((-1,-2))
    prev=initial
    inc=torch.zeros_like(initial)
    for tick in range(T):
        if tick%5==0:
            j=tick//5
            vertical=first if j%2==0 else ~first
            velocity=1.2*torch.sin(loc[None,None,:]+phase[j])
            theta=-dt/n*velocity*f[None,:,None]
            rot=torch.complex(theta.cos(),theta.sin())
        # Work in the coordinates of the active shear for this half cycle.
        def swap(y):return torch.where(vertical,y,y.transpose(-2,-1))
        z=swap(x)
        for _ in range(n):
            hat=FFT(z)*damp
            z=torch.fft.ifft(torch.fft.fft(torch.fft.ifft(hat,dim=-1)*rot,dim=-1)*damp,dim=-1)
            z=torch.fft.ifft(z,dim=-2).real
        x=swap(z)
        power=x.square().mean((-1,-2))
        inc=torch.maximum(power-prev,inc)
        prev=power
        fields.append(x)
    return torch.stack(fields,1),inc


def test(dev):
    # The first step of a shear on one Fourier mode can be evaluated
    # in real space between the heat solves, independently of the code path.
    q=torch.arange(N,device=dev,dtype=D)*(2.*torch.pi/N)
    x=torch.sin(2.*q[None,:,None]+3.*q[None,None,:])
    flag=torch.ones(1,1,1,device=dev,dtype=torch.bool)
    phase=torch.zeros((T+4)//5,1,1,1,device=dev,dtype=D)
    dt=torch.full_like(flag,.4,dtype=D)
    num=shear((x,flag,phase,dt),1)[0][:,1]
    f=torch.fft.fftfreq(N,1./(2*torch.pi),device=dev,dtype=D)
    damp=(-.11*dt*(f[None].square()+f[:,None].square())).exp()
    expected=torch.sin(2.*q[None,:,None]+3.*q[None,None,:]-2.*f[1]*dt*1.2*q.sin())
    expected=INV(FFT(expected*damp[:,2:3,3:4])*damp).real
    torch.testing.assert_close(num,expected,rtol=1.e-10,atol=1.e-11)


def root(home,n):
    assert n in (4,8,16,32)
    return home/ROOT/str(n)


def accepted(r):
    return r["drift"]<1.e-9 and r["mass"]<1.e-9 and (
        r["rel"]<1.e-9 if r["system"]=="Surface"else r["rel"]<=.002)


def path(home,n,i,p,g,k):return root(home,n)/str(i)/f"{p}_{g}_{k}.npz"


@torch.no_grad()
def run(home,i,n):
    configure()
    assert i in SLOTS and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    test("cuda")
    for k,p in enumerate(NAMES):
        args=initial(i,k,"cuda")
        if not k:
            z,drift,rel=surface(args)
        else:
            z,a=shear(args,n)
            fine,b=shear(args,n*2)
            drift=torch.maximum(a,b)
            rel=((z-fine).square().mean((-1,-2))/fine.square().mean((-1,-2))).sqrt().amax(1)
            del fine
        assert z.isfinite().all()and z.shape==(B,T+1,N,N)
        mass=(z.mean((-1,-2))-z[:,0].mean((-1,-2))[:,None]).abs().amax(1)
        rows=[dict(system=p,slot=i,case=j,seed=rng(i,k),substeps=n if k else 0,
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
