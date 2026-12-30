"""Blind discrete tests specified in RESERVE74.md. No model code here."""
from pathlib import Path
import sys,torch,numpy as np
from . import layout74 as l
from .registry import ar,save,table,checked,SLOTS
from .holdout70 import ROLES
from reach53.budget import configure,clock

NAMES=("Sine","Phase")
ROOT="checks74a"
SIZE=160
TICKS=84
WIDTH=(2.7,5.5,10.5)
DELTAS=((.18,.54,1.08),(.15,.45,.90))
BATCH=18
BASE=74439000
SUB=(24,48,96,192)


def seed(i,k):return BASE+i+100*k


def draw(i,k,device):
    r=torch.Generator(device=device).manual_seed(seed(i,k))
    a=torch.fft.fftfreq(SIZE,d=1./SIZE,device=device,dtype=torch.float64)
    rho=torch.hypot(a[:,None],a[None])
    def col(x):return torch.tensor(x,device=device,dtype=torch.float64).view(-1,1,1)
    s=col(WIDTH).repeat_interleave(6,0)
    dt=col(DELTAS[k]).repeat_interleave(2,0).repeat(3,1,1)
    amp=(-.5*((rho/s-1.)/.40).square()).exp()*((rho>0)&(rho<=25))
    def init(scale):
        z=torch.randn((BATCH,SIZE,SIZE),device=device,generator=r,dtype=torch.float64)
        p=torch.fft.ifft2(amp*torch.fft.fft2(z)).real
        return scale*p/p.square().mean((-1,-2),True).sqrt()
    if k==0:return init(1.1),init(.42),dt
    return init(.18),None,dt


def lap(x):
    return torch.roll(x,1,-2)+torch.roll(x,-1,-2)+torch.roll(x,1,-1)+torch.roll(x,-1,-1)-4.*x


def monitor(x,p):
    grad=-.5*x*lap(x)
    if p is None:return (4.*grad+.25*(x.square()-1.).square()).mean((-1,-2))
    return (grad+.5*p.square()+.09*(1.-x.cos())).mean((-1,-2))


def multipliers(step):
    t=torch.arange(SIZE,device=step.device,dtype=torch.float64)
    c=4.*(torch.pi*t/SIZE).sin().square()
    ell=c[:,None]+c[None,:SIZE//2+1]
    z=step*ell*(1.-4.*ell)
    # Stable phi-functions at the conserved zero mode and near neutrality.
    small=z.abs()<1.e-4
    safe=torch.where(small,torch.ones_like(z),z)
    p=torch.where(small,1.+z*(.5+z*(1./6+z/24.)),z.expm1()/safe)
    q=torch.where(small,.5+z*(1./6+z*(1./24+z/120.)),(p-1.)/safe)
    return z.exp(),-step*ell*p,-step*ell*q


def evolve(initial,count,ticks=TICKS):
    x,p,dt=initial
    step=dt/count
    e0=monitor(x,p)
    m0=x.mean((-1,-2))
    drift=torch.zeros_like(e0)
    mass=drift
    fields=[x]
    if p is None:
        a,b,c=multipliers(step)
        fft=torch.fft.rfft2
        inv=torch.fft.irfft2
        w=fft(x)
    else:
        def f(x):return lap(x)-.09*x.sin()
        acc=f(x)
    for t in range(ticks):
        for _ in range(count):
            if p is not None:
                p1=p+(.5*step)*acc
                x=x+step*p1
                acc=f(x)
                p=p1+(.5*step)*acc
            else:
                non=fft(x*x*x)
                nxt=a*w+b*non
                y=inv(nxt)
                w=nxt+c*(fft(y*y*y)-non)
                x=inv(w)
        fields.append(x)
        delta=monitor(x,p)/e0-1.
        drift=torch.maximum(drift,delta.abs()if p is not None else delta)
        if p is None:mass=torch.maximum(mass,(x.mean((-1,-2))-m0).abs())
    return torch.stack(fields,1),drift,mass


def directory(home,n):return home/ROOT/str(n)


def file(home,n,i,name,g,role):
    assert role in ROLES and name in NAMES and g in l.GAPS
    return directory(home,n)/str(i)/f"{name}_{g}_{role}.npz"


def ok(row):
    return row["rel"]<=.005 and row["drift"]<=.001 and row["mass"]<1.e-9


def check_math(device):
    # Check the sign and factors of both gradients on a deterministic
    # analytic mode without using any test state.
    t=torch.arange(SIZE,device=device,dtype=torch.float64)
    u=(2.*torch.pi*(t[:,None]*5+t[None]*2)/SIZE).sin()[None]
    lam=4.*sum(np.sin(np.pi*f/SIZE)**2 for f in (5,2))
    torch.testing.assert_close(lap(u),-lam*u,atol=5.e-13,rtol=1.e-10)
    z=torch.tensor([[[.05]]],device=device,dtype=torch.float64)
    a,b,c=multipliers(z)
    assert float(a[0,0,0])==1. and float(b[0,0,0])==float(c[0,0,0])==0.
    expected=u*(lam*(1.-4.*lam))+lap(u**3)
    eps=1.e-7
    p=evolve((u,None,z*eps/.05),1,1)[0][:,1]
    torch.testing.assert_close((p-u)/eps,expected,rtol=1.e-5,atol=2.e-7)
    f=evolve((u,torch.zeros_like(u),z),3,2)[0]
    torch.testing.assert_close(f[:,0],u)


@torch.no_grad()
def run(home,i,n,device="cuda"):
    configure()
    assert n in SUB and i in SLOTS and torch.cuda.device_count()==1
    assert "A800" in torch.cuda.get_device_name()
    check_math(device)
    for k,name in enumerate(NAMES):
        start=clock(device)
        initial=draw(i,k,device)
        v,d,m=evolve(initial,n)
        finer,d1,m1=evolve(initial,n*2)
        assert v.isfinite().all()and finer.isfinite().all()
        d=torch.maximum(d,d1)
        m=torch.maximum(m,m1)
        diff=((v-finer).square().sum((-1,-2))/finer.square().sum((-1,-2))).sqrt().amax(1)
        del finer
        audit=[]
        for j in range(BATCH):
            r=dict(system=name,slot=i,case=j,seed=seed(i,k),substeps=n,
                width=WIDTH[j//6],interval=DELTAS[k][j//2%3],
                drift=float(d[j]),mass=float(m[j]),rel=float(diff[j]))
            audit.append(r)
        doc=directory(home,n)/str(i)/(name+".json")
        files={}
        if all(map(ok,audit)):
            field=v[:,:,16:144,16:144].float()
            for g in l.GAPS:
                items=l.read(field,g)
                files[str(g)]={key:save(file(home,n,i,name,g,key),v=t.cpu().numpy())for key,t in items.items()}
        ar.put(doc,dict(files=files,audit=audit))
        print("complete",i,name,n,float(d.max()),float(m.max()),float(diff.max()),clock(device)-start,flush=True)
    print("end",i,flush=True)


def collect(home,n):
    summary={}
    rows=[]
    for k,name in enumerate(NAMES):
        docs=[]
        for i in SLOTS:
            doc=ar.get(directory(home,n)/str(i)/(name+".json"))
            assert len(doc["audit"])==BATCH
            for j,r in enumerate(doc["audit"]):
                assert (r["system"],r["slot"],r["case"],r["seed"],r["substeps"])==(name,i,j,seed(i,k),n)
                rows.append(r)
            docs.append(doc)
        valid=all(ok(r)for doc in docs for r in doc["audit"])
        if valid:
            for i,doc in enumerate(docs):
                for g in l.GAPS:
                    for role in ROLES:
                        assert ar.stamp(file(home,n,i,name,g,role))==doc["files"][str(g)][role]
        summary[name]=dict(passed=valid,substeps=n,docs=docs)
        print(name,n,valid,*[max(x[key]for v in docs for x in v["audit"])for key in ("drift","mass","rel")])
    root=directory(home,n)
    table(root/"numerics.csv",rows)
    inv=root/"inventory.json"
    ar.put(inv,dict(summary=summary,audit=ar.stamp(root/"numerics.csv"),
            solver=ar.stamp(Path(__file__)),geometry=ar.stamp(Path(l.__file__))))
    print("inventory",n,ar.stamp(inv),flush=True)


def inputs(home,n,key):
    root=directory(home,n)
    v=checked(root/"inventory.json",key)
    assert v["solver"]==ar.stamp(Path(__file__)) and v["geometry"]==ar.stamp(Path(l.__file__))
    assert v["audit"]==ar.stamp(root/"numerics.csv")
    return v["summary"]


def values(home,desc,name,g,role):
    spec=desc[name]
    assert spec["passed"]
    return np.concatenate([ar.load(file(home,spec["substeps"],i,name,g,role),
               doc["files"][str(g)][role])["v"]for i,doc in enumerate(spec["docs"])])


if __name__=="__main__":
    job,i,path,n=sys.argv[1:]
    if i=="collect":collect(Path(path),int(n))
    else:run(Path(path),int(i),int(n))
