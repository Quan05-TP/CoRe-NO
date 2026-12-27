"""Withheld 2D Boussinesq convection with stress-free isothermal boundaries.

The computational torus has width and height two. The physical vertical
coordinate is z in [0,1]. Reflect theta and vorticity oddly about z=0
and z=1. u=psi_z, w=-psi_x, omega=w_x-u_z=-Laplacian(psi). Temperature
is 1-z+theta. Time is in free-fall units.
"""
from pathlib import Path
import sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.fft import rfft2,irfft2
from design43 import records as R
from interval46 import cases as C,geometry as G

CASES=[(ra,pr,s)for ra in (20000,50000,100000,200000)for pr in (.7,1.,4.)for s in (0,1)]
POINTS=np.array(C.sites()+G.CORE)
END=(10,15,20)
GAPS=(1,5,20)
TICKS=sorted(set(end*20-k*h for end in END for k in range(5)for h in GAPS)|{0,5,20,100})


class Solver:
    def __init__(self,n,ra,pr):
        self.n=n
        f=np.fft.fftfreq(n)*n
        g=np.fft.rfftfreq(n)*n
        self.mask=((np.abs(f[:,None])<n/3-.25)&(g[None,:]<n/3-.25)&(g[None,:]!=0.))
        self.iz=1j*np.pi*g[None,:]
        self.ix=1j*np.pi*f[:,None]
        k2=(np.pi*f[:,None])**2+(np.pi*g[None,:])**2
        self.inv=np.divide(1.,k2,out=np.zeros_like(k2),where=k2>0.)
        self.damp=np.array([np.sqrt(pr/ra),1./np.sqrt(ra*pr)])[:,None,None]*k2
        self.calls=0
        self.umax=0.

    def initial(self,seed):
        n=self.n
        x=2.*np.arange(n)[:,None]/n
        z=x.T
        r=np.random.default_rng(seed)
        temp=0.
        for k in range(1,9):
            for m in range(1,6):
                phase=r.uniform(-np.pi,np.pi)
                temp+=r.normal()*np.sin(np.pi*m*z)*np.cos(np.pi*k*x+phase)/(1.+k*k+m*m)**.65
        temp*=.012/np.sqrt(np.mean(temp**2))
        return self.project(rfft2(np.stack([np.zeros_like(temp),temp])))

    def project(self,a):
        # Odd in z means F(-kx,kz)=-conj(F(kx,kz)), including kx=0.
        return self.mask*(a-np.conj(a[:,(-np.arange(self.n))%self.n]))*.5

    def rhs(self,a):
        psi=self.inv*a[0]
        terms=np.stack((self.iz*psi,-self.ix*psi,self.ix*a[0],self.iz*a[0],
                        self.ix*a[1],self.iz*a[1]))
        u,w,ox,oz,tx,tz=irfft2(terms)
        if self.calls%20==0:self.umax=max(self.umax,float(np.max(np.abs(u)+np.abs(w))))
        self.calls+=1
        src=rfft2(np.stack((-u*ox-w*oz,w-u*tx-w*tz)))
        src[0]+=self.ix*a[1]
        return self.mask*src-self.damp*a

    def step(self,a,dt):
        k1=self.rhs(a)
        k2=self.rhs(a+.5*dt*k1)
        k3=self.rhs(a+.5*dt*k2)
        k4=self.rhs(a+dt*k3)
        return self.project(a+(dt/6.)*(k1+2.*k2+2.*k3+k4))


def simulate(case,n):
    ra,pr,s=CASES[case]
    base=Solver(n,ra,pr)
    seed=528031+case*1009
    a=base.initial(seed)
    steps=10*(n//96)
    dt=.05/steps
    assert n in (96,192)
    snapshots=[]
    residual=0.
    tail=[]
    for j in range(401):
        if j in TICKS:
            q=irfft2(a[1])
            assert np.isfinite(q).all()
            residual=max(residual,float(np.max(np.abs(q[:,[0,n//2]]))))
            total=q[:,:n//2+1]+1.-np.arange(n//2+1)*2./n
            snapshots.append(total[::n//96,::n//96])
            energy=np.abs(a[1])**2
            k=np.abs(np.fft.fftfreq(n)*n)[:,None]
            tail.append(float(energy[np.maximum(k,np.arange(n//2+1)[None,:])>=n*.27].sum()/energy.sum()))
        if j<400:
            for _ in range(steps):a=base.step(a,dt)
    y=np.stack(snapshots)
    cfl=base.umax*dt*n/2.
    assert y.shape==(len(TICKS),96,49)and residual<1.e-9 and np.isfinite(cfl)
    return y,dict(ra=ra,pr=pr,seed=seed,case=case,n=n,dt=dt,cfl=cfl,boundary=residual,
                  tail=max(tail),range=[float(y.min()),float(y.max())],hash=R.sha(y.tobytes()))


def windows(y,case):
    x,z=POINTS.T-10
    w=[]
    m=[]
    for end in END:
        for h in GAPS:
            idx=[TICKS.index(end*20-k*h)for k in (4,3,2,1,0)]
            block=y[idx]
            for stride in (1,2):
                for p in (12,36,60,84):
                    for q in (20,28):
                        a=(p+x*stride)%96
                        b=q+z*stride
                        assert b.min()>=0 and b.max()<=48
                        w.append(block[:,a,b])
                        m.append([0,case//2,stride,h])
    return np.array(w,dtype="f"),np.array(m,dtype="i")


def run_one(args):
    root,case,n=args
    out=root/f"case{case}_{n}.npy"
    meta=out.with_suffix(".json")
    if meta.exists():
        d=R.read(meta)
        assert R.sha(np.load(out,allow_pickle=False).tobytes())==d["hash"]
        return d
    start=time.monotonic()
    y,d=simulate(case,n)
    import io
    b=io.BytesIO()
    np.save(b,y,allow_pickle=False)
    R.put(out,b.getvalue())
    R.put(meta,R.encode(d))
    print("field",case,n,round(time.monotonic()-start,1),d["cfl"],d["tail"],flush=True)
    return d


def generate(home,jobs=2):
    folder=home/"Boussinesq52"
    folder.mkdir(exist_ok=True,parents=True)
    check=[2,20]
    todo=[(folder,i,96)for i in range(24)]+[(folder,i,192)for i in check]
    with ProcessPoolExecutor(max_workers=jobs)as pool:rows=list(pool.map(run_one,todo))
    def data(i,n=96):return np.load(folder/f"case{i}_{n}.npy",allow_pickle=False)
    convergence={}
    for i in check:
        a,b=data(i),data(i,192)
        err=lambda z:np.sqrt(np.mean(z*z,axis=(1,2)))
        background=1.-np.arange(49)/48.
        abs_err=err(a-b)
        rel=abs_err/err(b-background)
        assert np.isfinite(rel).all() and rel[0]<1.e-9
        convergence[str(i)]=[[t/20.,float(v),float(e)]for t,v,e in zip(TICKS,rel,abs_err)]
        print("refinement",i,[round(rel[TICKS.index(j)],7)for j in (5,20,100,200,300,400)],flush=True)
    all_w,all_m=zip(*(windows(data(i),i)for i in range(24)))
    a=np.concatenate(all_w)
    m=np.concatenate(all_m)
    x,y,m=C.subset(a[:,:,:-16],a[:,-1,-16:]-a[:,-2,-16:],m)
    assert len(x)==3456
    info=dict(archive="LayerDNS",rows=len(x),index=dict(version=1,records=rows,convergence=convergence),
              inputs=C.pack(home/"LayerDNSInputs.zip",dict(x=x)),
              labels=C.pack(home/"LayerDNSLabels.zip",dict(y=y,meta=m)))
    R.put(home/"LayerDNSFields.json",R.encode(info))
    print("complete",R.pin(info),flush=True)


if __name__=="__main__":generate(Path(sys.argv[1]),int(sys.argv[2]))
