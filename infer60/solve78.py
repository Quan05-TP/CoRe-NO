"""Two additional hidden-state panels defined in RESERVE78.md."""
import sys,torch,numpy as np
from pathlib import Path
from . import layout74 as l
from .registry import SLOTS,ar,save,table,checked
from .holdout70 import ROLES
from reach53.budget import configure

N=160
B=18
T=84
NAMES=("Alfven","Plate")
ROOT="checks78a"
BASE=78452000
WIDTH=(2.7,5.5,10.5)
INTERVAL=((.22,.76,1.9),(.31,1.15,3.2))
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
    shape=(-.5*((rho/sm-1)/.4).square()).exp()*((rad>0.)&(rad<=25.))
    def field():
        z=torch.randn(B,N,N,device=dev,generator=gen,dtype=D)
        x=INV(FFT(z)*shape).real
        return FFT(x/x.square().mean((-1,-2),True).sqrt())*((rad>0.)&(rad<=25.))
    x,y=field(),field()
    if k==0:
        speed=.35+2.15*u(B,1,1)
        orient=2*torch.pi*u(B,1,1)
        dx=orient.cos()*speed*dt
        dy=orient.sin()*speed*dt
        phase=2*torch.pi/N*(dx*f[:,None]+dy*f[None,:])
        return x,y,phase
    theta=field()
    alpha=.2+1.15*u(B,1,1)
    beta=.04*(.85/.04)**u(B,1,1)
    return x,y,theta,alpha,beta,dt*(2*torch.pi/N)**2*rad.square()


def energy(*parts):return sum(t.abs().square().sum((-1,-2))for t in parts)


def alfven(args):
    u,b,phi=args
    plus,minus=.5*(u+b),.5*(u-b)
    co,si=phi.cos(),1j*phi.sin()
    base=energy(u,b)
    values=[INV(u).real]
    drift,rel=[],[]
    for t in range(1,T+1):
        eps=torch.exp(1j*phi*t)
        z=plus*eps+minus*eps.conj()
        u,b=co*u+si*b,co*b+si*u
        drift.append((energy(u,b)/base-1).abs())
        rel.append((energy(u-z)/energy(z)).sqrt())
        r=INV(z)
        assert r.imag.abs().max()<1.e-11
        values.append(r.real)
    return torch.stack(values,1),torch.stack(drift).amax(0),torch.stack(rel).amax(0)


def plate(args):
    q,p,v,alpha,beta,rate=args
    zero=torch.zeros_like(alpha)
    one=torch.ones_like(alpha)
    H=torch.cat((zero,one,zero,-one,zero,alpha,zero,-alpha,-beta),-1).view(B,3,3)
    eigen,vec=torch.linalg.eig(H)
    assert torch.linalg.cond(vec).max()<100.
    current=torch.stack((q,p,v),-1)
    amplitudes=torch.einsum("bij,bxyj->bxyi",torch.linalg.inv(vec),current)
    coeff=amplitudes*vec[:,None,None,1,:]
    transition=accurate_exp(rate[...,None,None]*H[:,None,None]).to(q.dtype)
    start=energy(q,p,v)
    prev=start
    out=[INV(p).real]
    drift,rel=[],[]
    for t in range(1,T+1):
        current=(transition@current[...,None])[...,0]
        z=(coeff*torch.exp(t*rate[...,None]*eigen[:,None,None])).sum(-1)
        now=energy(*current.unbind(-1))
        drift.append((now-prev).clamp_min(0.)/start)
        rel.append((energy(current[...,1]-z)/energy(z)).sqrt())
        prev=now
        r=INV(z)
        assert r.imag.abs().max()<1.e-11
        out.append(r.real)
    return torch.stack(out,1),torch.stack(drift).amax(0),torch.stack(rel).amax(0)


def accurate_exp(matrix):
    # Independent reference for the repeated step on the same modes.
    # With infinity norm <=1/4, Taylor's remainder after degree 18
    # is below exp(1/4) * (1/4)**19 / 19!. Uniformly scale, then square.
    norm=matrix.abs().sum(-1).max().item()
    power=max(0,int(np.ceil(np.log2(4.*norm))))
    z=matrix/(2**power)
    eye=torch.eye(3,device=z.device,dtype=z.dtype)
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
        z,drift,rel=(alfven if k==0 else plate)(args)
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
