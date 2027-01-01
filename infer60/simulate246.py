"""H246. Independent development generator for limited-aperture transfer.

Randomized priors, not release-specific constants. Evolves a unit-spaced
64-square torus. Entire trajectories stay on the cluster. The second
component, when present, is unobserved. Never import reserve files.
"""
from pathlib import Path
from functools import lru_cache
import torch,numpy as np,sys
from . import prepare188 as old,predict201 as p
from .registry import ar,table,save
from .report69 import archive
D=torch.double
N=64
STAGE="sim246a"
SEED=482339
GROUPS=("Resonate","Convert","Diffuse","Momentum","Shear","Injected","Bands","Instability")


@lru_cache(None)
def grid(dev):
    k=2.*np.pi*torch.fft.fftfreq(N,device=dev,dtype=D)
    x,y=k[:,None],k[None]
    lap=x*x+y*y
    m=torch.arange(N,device=dev,dtype=D)*(2.*np.pi/N)
    low=(x.abs()<=2.*np.pi*21/N)&(y.abs()<=2.*np.pi*21/N)
    return (x,y,lap,m,low)


def sample(j,count,seed):
    dev="cuda"
    g=torch.Generator(device=dev).manual_seed(seed+j*47039)
    x,y,p,angle,low=grid(dev)
    rnd=lambda *s:torch.randn(*s,device=dev,dtype=D,generator=g)
    a=lambda *s:torch.rand(*s,device=dev,dtype=D,generator=g)
    uni=lambda l,h:l+(h-l)*a(count,1,1)
    scaled=lambda l,h:l*(h/l)**a(count,1,1)
    cutoff=torch.floor(uni(1.,11.))
    width=(2.*np.pi/N)*cutoff
    kernels=[torch.exp(-.6*p/width.square()),
        (p<=width.square()).double(),(p+width.square()).pow(-uni(.95,2.5)),
        (torch.abs(x)<=width).double()*(torch.abs(y)<=width).double()]
    s=uni(0,1)
    H=torch.where(s<.28,kernels[0],torch.where(s<.56,kernels[1],torch.where(s<.78,kernels[2],kernels[3])))
    def random_field():
        noise=rnd(count,N,N)
        centers=torch.where(a(count,N,N)<scaled(1.,48.)/(N*N),noise.abs(),0.)
        v=torch.where((s<.12)&(centers.sum((1,2),True)>0.),centers,noise)
        r=torch.fft.ifft2(torch.fft.fft2(v)*(p>0)*low*H).real
        return r/r.abs().amax((1,2),True).clamp_min(1.e-12)
    r=random_field()
    r2=random_field()
    amp=scaled(.4,2.)
    u=amp*(r+uni(-.3,.3))
    v=amp*r2
    a1=scaled(.05,1.8)
    a2=scaled(.01,.44)
    a3=scaled(.015,.25)
    a4=scaled(.08,.72)
    a5=uni(-.35,.35)
    a6=uni(-.35,.35)
    theta=uni(-np.pi,np.pi)
    k=torch.floor(uni(1.,7.))
    l=torch.floor(uni(-2.,3.))
    pattern=(k*angle[:,None]+l*angle[None]+theta).sin()
    pattern=torch.where(uni(0.,1.)<.4,pattern.mT,pattern)
    if j==0:
        v=v*uni(0.,.8)*a1*torch.where(uni(0.,1.)<.4,0.,1.)
        a1=scaled(.18,3.1)
        a2=scaled(.0001,.022)
    if j==1:
        u=(.65+uni(.01,.37)*r).clamp(.18,1.)
        v=uni(.02,.24)*(1.+r2)
        a3=uni(.004,.07)
        a4=uni(.018,.077)
    if j==2:
        u=.5+.47*r
        a1=scaled(.035,2.)
        a2=scaled(.004,.26)
    if j==3:
        u,v=u*.72,v*.72
        a1=scaled(.01,.55)
        a2=scaled(.045,.72)
    if j in (4,5):
        a1=scaled(.001,.52)
        a2=scaled(.004,.11)
        a3=scaled(.0004,.11)if j==5 else a3*0.
    if j==6:
        a4=scaled(.12,1.04)
        a1=scaled(.6,22.)
        a2=uni(.002,.19)
        a3=scaled(.015,.26)
    if j==7:
        a1=scaled(.035,.38)
        a2=a1*scaled(.5,9.)
        a3=scaled(.025,.25)
    age=a(count,6).argsort(1)[:,:2]+13
    return (u,v,a1,a2,a3,a4,a5,a6,pattern),age


def evolve(args,j,sub):
    u,v,a,b,c,d,e,f,force=args
    x,y,p,_,low=grid(u.device)
    ft=lambda z:torch.fft.fft2(z)*low
    inv=lambda z:torch.fft.ifft2(z).real
    U,V=ft(u),ft(v)
    out=[inv(U)]
    if j==0:
        rate=a*p.sqrt()
        for t in range(1,19):
            flow=U*(rate*t).cos()+V*(torch.sinc(rate*t/np.pi)*t)
            out.append(inv(flow*(-b*p*t).exp()))
        return torch.stack(out,1)
    X,Y=1j*x,1j*y
    h=1./sub
    linear=-a*p
    if j==1:linear=-a*.24*p
    if j==2:linear=linear-1j*(e*x+f*y)
    if j in (4,5):linear=linear-.002
    if j==6:linear=b-a*(p-d.square()).square()
    if j==7:linear=a*p-b*p.square()
    kernel=(.5*h*linear).exp()
    def deriv(Z):
        return inv(X*Z),inv(Y*Z)
    def rhs(U,V):
        u=inv(U)
        if j==1:
            v=inv(V)
            val=u*v.square()
            return ft(c*(1.-u)-val),ft(val-(c+d)*v)
        if j==2:return ft(b*u*(1.-u)),None
        if j==3:
            v=inv(V)
            ux,uy=deriv(U)
            vx,vy=deriv(V)
            return ft(-b*(u*ux+v*uy)),ft(-b*(u*vx+v*vy))
        if j in (4,5):
            dx,dy=deriv(U/p.clamp_min(1.e-10))
            ux,uy=deriv(U)
            return ft(b*(ux*dy-uy*dx)+c*force),None
        if j==6:return ft(-c*u**3+.05*e*u.square()),None
        if j==7:
            ux,uy=deriv(U)
            return ft(-.5*c*(ux*ux+uy*uy)),None
        raise AssertionError(j)
    pair=j in (1,3)
    kernel2=kernel.sqrt()if j==1 else kernel
    for t in range(18):
        for m in range(sub):
            Z=U*kernel
            W=V*kernel2 if pair else None
            k1,g1=rhs(Z,W)
            k2,g2=rhs(Z+.5*h*k1,W+.5*h*g1 if pair else None)
            k3,g3=rhs(Z+.5*h*k2,W+.5*h*g2 if pair else None)
            k4,g4=rhs(Z+h*k3,W+h*g3 if pair else None)
            U=(Z+h/6.*(k1+2.*k2+2.*k3+k4))*kernel
            if pair:V=(W+h/6.*(g1+2.*g2+2.*g3+g4))*kernel2
        out.append(inv(U))
    return torch.stack(out,1)


def gather(z,clock):
    a,_,_,_,_=old.layout(64)
    h0,q0,y0=a,old.short.l.array(14)[0],old.short.l.TARGET
    b=torch.arange(len(z),device=z.device)[:,None,None]
    def read(addr,time):
        x,y,t=torch.as_tensor(addr,device=z.device).T
        return z[b,t+time[...,None],x+32,y+32]
    h=read(h0,clock[:,:1]*0)[:,0]
    q=read(q0,clock)
    pairs=read(y0,clock).reshape(len(z),2,2,16)
    return h,q,pairs[:,:,1].double()-pairs[:,:,0].double()


def file(root,j,shard):return root/f"{j}_{shard}.npz"
BATCH=64
BLOCKS=32
SIZE=BLOCKS*BATCH


@torch.no_grad()
def run(root,home,j):
    tick=lambda:p.b.clock("cuda")
    p.b.timecheck()
    t=tick()
    sub=(1,4,3,6,4,4,6,6)[j]
    for shard in range(BLOCKS):
        name=file(root,j,shard)
        tag=name.with_suffix(".json")
        if tag.exists():
            assert ar.stamp(name)==ar.get(tag)["sha"]
            continue
        args,clock=sample(j,BATCH,SEED+shard*587671)
        z=evolve(args,j,sub)
        assert z.isfinite().all()and float(z.abs().amax())<500.,(j,shard,float(z.abs().amax()))
        if shard==0:
            fine=evolve([a[:4]for a in args],j,sub*2)
            delta=float((z[:4]-fine).square().mean().sqrt()/fine.square().mean().sqrt())
            print("refinement",j,delta,flush=True)
        else:delta=None
        h,q,y=gather(z.float(),clock)
        assert old.short.verify(h,14)and h.shape==(BATCH,4060)and q.shape==(BATCH,2,75)
        score=y.std(-1)
        sha=save(name,h=h.cpu().numpy(),q=q.cpu().numpy(),y=y.cpu().numpy(),age=clock.cpu().numpy())
        ar.put(tag,dict(sha=sha,group=j,shard=shard,seconds=tick()-t,step=delta,mean=float(score.mean()),
                        max=float(score.max()),flat=int((score<1.e-12).sum())))
        if shard%8==7:print(j,shard,tick()-t,flush=True)
    print("end",j,flush=True)


def seal(root,home):
    rows=[]
    for j in range(8):
        for shard in range(BLOCKS):
            name=file(root,j,shard)
            item=ar.get(name.with_suffix(".json"))
            assert (j,shard,ar.stamp(name))==(item["group"],item["shard"],item["sha"])
            rows.append(item)
    assert len(set(v["sha"]for v in rows))==len(rows)
    table(root/"checks.csv",rows)
    print("refinement",[(r["group"],r["step"])for r in rows if r["step"]is not None])
    print("locked",ar.stamp(root/"checks.csv"),"flat",sum(v["flat"]for v in rows))
    archive(home,root,["checks.csv"],"pack246_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
