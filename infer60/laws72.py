"""Two hidden evolution laws on a torus, isolated from the estimators.

All continuum notation refers to the dimensionless model. Only the specified
finite grid and discrete integration schemes are tested. No query values are
read by the comparison code before publication of the observation commitment.
"""
from pathlib import Path
import sys, math, time
import torch
import numpy as np
from reach53.budget import configure,clock
from . import grid68 as grid
from .registry import ar, save, checked, table, SLOTS
from .holdout70 import ROLES

NAMES=("Density","Rossby")
SIZE=160
WIDTH=(2.7,5.5,10.5)
SPACING=((.25,.75,1.5),(.125,.375,.75))
SUBSTEPS=(8,12)
SEEDS=72401000
CENTERS=((64,48),(64,112),(96,48),(96,112))
END=tuple(range(28,85,8))
GAPS=(14,4)
BATCH=18
TOTAL=BATCH*len(SLOTS)
ROOT="split72a"
PLANS=tuple((p,g)for p in NAMES for g in GAPS)
SITES=TOTAL*len(CENTERS)
COUNT=SITES*len(END)
assert COUNT==4608


def key(p,g):
    assert (p,g) in PLANS
    return p+"_"+str(g)


def addr(g,device):
    old=grid.source_book("Cavity",g)[0]
    q=grid.layout("Cavity",g)
    ans=grid.TARGET
    out=[]
    for x,y in CENTERS:
        tt=np.array([(x,y,t)for t in END])
        past=old+np.array([x,y,0])
        now=q[None]+tt[:,None,None]
        target=ans[None]+tt[:,None]
        assert past[:,2].max()<now[...,2].min()
        assert not set(map(tuple,target.reshape(-1,3)))&set(map(tuple,now.reshape(-1,3)))
        out.append(dict(history=past,pilot=now[:,0,:27],extra=now[:,:,27:],answer=target))
    d={k:np.stack([r[k]for r in out])for k in ROLES}
    for ix in d.values():
        assert ix.min()>=0 and ix[...,:2].max()<SIZE and ix[...,2].max()<=max(END)
    return {k:torch.as_tensor(v,device=device)for k,v in d.items()}


def measure(v,g):
    assert v.shape==(BATCH,max(END)+1,SIZE,SIZE) and v.dtype==torch.float64
    data={}
    for role,ix in addr(g,v.device).items():
        a,b,t=ix.unbind(-1)
        value=v[:,t,a,b].float().flatten(0,1)
        if role=="answer":
            value=value.double()
            value=value[...,16:]-value[...,:16]
        assert value.isfinite().all()
        data[role]=value.contiguous().cpu().numpy()
    return data


def gridfreq(device):
    idx=torch.fft.fftfreq(SIZE,1./SIZE,device=device,dtype=torch.double)
    i,j=idx[:,None],idx[None,:]
    return i,j,2.*math.pi*i/SIZE,2.*math.pi*j/SIZE


def energy(v):
    return v.abs().square().mean(dim=(-1,-2),keepdim=True)


def draw(slot,k,device):
    i,j,x,y=gridfreq(device)
    rng=torch.Generator(device=device).manual_seed(SEEDS+slot+100*k)
    rho=(i.square()+j.square()).sqrt()
    scale=torch.tensor(WIDTH,dtype=torch.double,device=device).repeat_interleave(6)[:,None,None]
    dt=torch.tensor(SPACING[k],dtype=torch.double,device=device).repeat_interleave(2).repeat(3)[:,None,None]
    z=torch.randn((BATCH,SIZE,SIZE),generator=rng,device=device,
                  dtype=torch.cdouble if k==0 else torch.double)
    spec=torch.fft.fft2(z)
    envelope=torch.exp(-.5*((rho/scale-1.)/.40).square())
    initial=spec*envelope*((rho>0)&(rho<=25))
    if k==0:
        u=torch.fft.ifft2(initial)
        return u/energy(u).sqrt(),dt
    div=x.square()+y.square()+.12**2
    speed=(energy(torch.fft.ifft2(initial*x))+energy(torch.fft.ifft2(initial*y))).sqrt()
    return -div*initial*(.28/speed),dt


def density(u,dt,n):
    _,_,x,y=gridfreq(u.device)
    step=dt/n
    phase=torch.exp(-.5j*step*(x.square()+y.square()))
    mass=energy(u)
    coeff=-.0125j*step
    def half(v):return v*torch.exp(coeff*v.abs().square())
    records=[u.abs().square()]
    drift=torch.zeros_like(mass)
    for t in range(max(END)):
        for _ in range(n):
            u=half(torch.fft.ifft2(phase*torch.fft.fft2(half(u))))
        records.append(u.abs().square())
        drift=torch.maximum(drift,(energy(u)/mass-1.).abs())
    return torch.stack(records,1),drift.flatten(),torch.zeros_like(drift).flatten()


class Vorticity:
    def __init__(self,device):
        i,j,x,y=gridfreq(device)
        self.mask=(3*i.abs()<SIZE)&(3*j.abs()<SIZE)
        self.divide=-1./(x*x+y*y+.12**2)
        self.dx=1j*x
        self.dy=1j*y
        self.d=torch.stack([self.dx*self.divide,self.dy*self.divide,
                    self.dx.expand_as(self.divide),self.dy.expand_as(self.divide)])
        self.linear=-.020*self.dx*self.divide

    def rhs(self,q):
        px,py,qx,qy=torch.fft.ifft2(q[:,None]*self.d).real.unbind(1)
        force=torch.fft.fft2(py*qx-px*qy)
        return force*self.mask+self.linear*q,(px.abs()+py.abs()).amax((-1,-2),keepdim=True)

    def solve(self,q,dt,n,steps=max(END)):
        step=dt/n
        def field():return torch.fft.ifft2(q*self.divide).real
        history=[field()]
        start=energy(q)
        cfl=torch.zeros_like(start)
        drift=torch.zeros_like(start)
        for t in range(steps):
            for _ in range(n):
                a,aa=self.rhs(q)
                b,bb=self.rhs(q+.5*step*a)
                c,cc=self.rhs(q+.5*step*b)
                d,dd=self.rhs(q+step*c)
                q=q+step*(a+d+2.*(b+c))/6.
                peak=torch.maximum(torch.maximum(aa,bb),torch.maximum(cc,dd))
                cfl=torch.maximum(cfl,step*peak)
            history.append(field())
            drift=torch.maximum(drift,(energy(q)/start-1.).abs())
        return torch.stack(history,1),drift.flatten(),cfl.flatten()

    def check(self):
        k,l=(2.*math.pi*j/SIZE for j in (3.,-5.))
        w=-.02*k/(k*k+l*l+.12**2)
        device=self.divide.device
        m=torch.arange(SIZE,device=device,dtype=torch.double)
        phase=k*m[:,None]+l*m[None,:]
        base=torch.cos(phase)
        q=torch.fft.fft2(base)*(-(k*k+l*l+.12**2))
        dt=torch.full((1,1,1),.75,dtype=torch.double,device=device)
        ans=self.solve(q[None],dt,12,steps=4)[0][0,-1]
        err=(ans-torch.cos(phase-w*3.)).abs().max().item()
        assert err<1.e-9,err
        return err


def item(home,slot,p,g,role):
    assert role in ROLES and slot in SLOTS
    return home/ROOT/str(slot)/(key(p,g)+"_"+role+".npz")


@torch.no_grad()
def generate(home,slot,device="cuda"):
    assert slot in SLOTS and torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    solver=Vorticity(device)
    test=solver.check()
    for k,name in enumerate(NAMES):
        doc=home/ROOT/str(slot)/(name+".json")
        if not doc.exists():
            begin=clock(device)
            initial,dt=draw(slot,k,device)
            solve=(density,solver.solve)[k]
            n=SUBSTEPS[k]
            v,drift,courant=solve(initial,dt,n)
            assert torch.isfinite(v).all()
            if slot==0:
                fine,d2,c2=solve(initial,dt,2*n)
                diff=(energy(v-fine)/energy(fine)).sqrt().flatten(1).amax(1)
                drift=torch.maximum(drift,d2)
                courant=torch.maximum(courant,c2)
                del fine
            else:diff=None
            print("accuracy",name,n,float(drift.max()),float(courant.max()),
                  float(diff.max()) if slot==0 else None,flush=True)
            assert drift.max()<.001 and courant.max()<.8
            if slot==0:assert diff.max()<.005
            paths={}
            for g in GAPS:
                rows=measure(v,g)
                paths[str(g)]={r:save(item(home,slot,name,g,r),v=rows[r])for r in ROLES}
            del v
            logs=[dict(system=name,slot=slot,case=i,width=WIDTH[i//6],dt=SPACING[k][i//2%3],
                     seed=SEEDS+slot+100*k,n=n,cfl=courant[i].item(),drift=drift[i].item(),
                     single_error=test if k else "",halfstep=diff[i].item() if slot==0 else "")
                  for i in range(BATCH)]
            ar.put(doc,dict(audit=logs,files=paths,elapsed=clock(device)-begin))
        verify(home,slot,name)
        print("complete",slot,name,flush=True)
    print("end",slot,flush=True)


def verify(home,i,p):
    report=home/ROOT/str(i)/(p+".json")
    d=ar.get(report)
    k=NAMES.index(p)
    assert len(d["audit"])==BATCH
    for j,row in enumerate(d["audit"]):
        assert row["seed"]==SEEDS+i+100*k and row["slot"]==i and row["case"]==j
        assert row["system"]==p and row["n"]==SUBSTEPS[k]
        assert row["drift"]<.001 and row["cfl"]<.8
        if i==0:assert row["halfstep"]<.005
        if k==1:assert row["single_error"]<1.e-9
    for g in GAPS:
        for r in ROLES:assert ar.stamp(item(home,i,p,g,r))==d["files"][str(g)][r]
    return d


def collect(home):
    docs={}
    rows=[]
    for p in NAMES:
        for i in SLOTS:
            data=verify(home,i,p)
            rows+=data["audit"]
            docs[p+str(i)]=data
    root=home/ROOT
    proof=root/"numerics.csv"
    table(proof,rows)
    q=root/"inventory.json"
    ar.put(q,dict(numerics=ar.stamp(proof),docs=docs,code=ar.stamp(Path(__file__)),
          systems=NAMES,centers=CENTERS,steps=END,gaps=GAPS))
    for p in NAMES:
        sel=[v for v in rows if v["system"]==p]
        print(p,len(sel),{k:max([v[k]for v in sel if v[k]!=""],default="")for k in (
              "cfl","drift","halfstep","single_error")},flush=True)
    print("H72 INPUT",ar.stamp(q),flush=True)


def inventory(home,hashcode):
    d=checked(home/ROOT/"inventory.json",hashcode)
    assert ar.stamp(home/ROOT/"numerics.csv")==d["numerics"] and tuple(d["steps"])==END
    assert ar.stamp(Path(__file__))==d["code"] and tuple(d["systems"])==NAMES
    return d["docs"]


def get(home,book,p,g,role):
    assert role in ROLES
    val=np.concatenate([ar.load(item(home,i,p,g,role),book[p+str(i)]["files"][str(g)][role])["v"]
                       for i in SLOTS])
    n,t=SITES,len(END)
    assert val.shape=={"history":(n,grid.prices("Cavity",g)["unique_history"]),
      "pilot":(n,t,27),"answer":(n,t,16),"extra":(n,t,6,48)}[role]
    assert np.isfinite(val).all()and val.dtype==(np.float64 if role=="answer"else np.float32)
    return val


if __name__=="__main__":
    cmd,i,folder=sys.argv[1:]
    configure()
    if cmd=="collect":collect(Path(folder))
    else:
        assert cmd==ROOT
        generate(Path(folder),int(i))
