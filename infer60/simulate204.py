"""H204. A more demanding independent discretization for development only.
Use the forward finite-difference alternatives at twice sensor resolution.
The spectrum is broadened and all nominal coefficients are randomized.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import simulate193 as old
from .registry import ar,save,table
from .report69 import archive
D=torch.double
CASES=("Conduction","Kinetics","Cascade","Incompressible","Bumpy","Oblique","Flow","Steep")
DEV=20413987


def parameters(j,count,seed):
    dev="cuda"
    g=torch.Generator(device=dev).manual_seed(seed+j*29033)
    unif=lambda *s:torch.rand(*s,device=dev,dtype=D,generator=g)
    rnd=lambda *s:torch.randn(*s,device=dev,dtype=D,generator=g)
    v=rnd(count,256,256)
    k=torch.fft.fftfreq(256,dtype=D,device=dev)*256.
    f=k.square()[:,None]+k.square()[None]
    c=(.11+.16*unif(count,1,1))if j<4 else (.012+.044*unif(count,1,1))
    gain=(-f*c).exp()
    gain[0:,0,0]=0.
    v=torch.fft.ifft2(torch.fft.fft2(v)*gain).real
    strength=.65+.55*unif(count)
    if j in (3,6):strength=strength*2.
    v=v*(strength[:,None,None]/v.square().mean((1,2),True).sqrt())
    if j==5:v=v+.3*rnd(count,1,1)
    d=.18+1.5*unif(count)
    if j in (0,1,4):d=d*4.
    if j in (2,5,7):d=d+.62
    if j in (3,6):d=d*1.6
    b=.23+1.32*unif(count)
    r=.013+.17*unif(count)
    omega=.004+.024*unif(count)
    src=(unif(count,2)-.5)*.015
    if j==5:
        sign=unif(count,2)*2.-1.
    else:sign=torch.zeros((count,2),device=dev,dtype=D)
    par=torch.stack([d,b,r,omega,*src.T,*sign.T],1)
    age=unif(count,6).argsort(1)[:,:2]+13
    return v,par,age


def evolve(x,beta,kind,sub=4):
    # Strang splitting on an independently discretized cell grid.
    # A fourth-order difference Laplacian is exponentiated exactly.
    k=torch.fft.fftfreq(256,dtype=x.dtype,device=x.device)*(2.*np.pi)
    lap=(32.*k.cos()-2.*(2.*k).cos()-30.)/3.
    r=lap[:,None]+lap[None]
    deriv=1j*(16.*k.sin()-2.*(2.*k).sin())/6.
    X,Y=deriv[:,None],deriv[None]
    wave=(torch.arange(256,dtype=x.dtype,device=x.device)-.5)*(np.pi/128.)
    w=wave[:,None]+wave[None]
    d,b,a,c,s,h,vx,vy=beta[...,None,None].unbind(1)
    ft=torch.fft.fft2
    inv=lambda y:torch.fft.ifft2(y).real
    dt=1./sub
    kernel=(dt*d*r*.5).exp()
    drift=vx*X+vy*Y
    source=s*w.sin()+h*w.cos()
    def rhs(y):
        if kind==1:return a*(y-y**3)
        if kind in (2,7):return inv((X+Y)*ft(y*y))*(-.5*b)
        if kind in (3,6):
            f=ft(y)
            p=f/(-r).clamp_min(1.e-12)
            return c*(inv(Y*p)*inv(X*f)-inv(X*p)*inv(Y*f))+source
        if kind==5:
            return -inv(drift*ft(y))-.5*b*inv(X*ft(y*y))
        raise RuntimeError(kind)
    def down(v):return v.reshape(-1,128,2,128,2).mean((2,4))
    values=[down(x)]
    for _ in range(18):
        if kind in (0,4):x=inv(ft(x)*(r*d).exp())
        else:
            for _ in range(sub):
                u=inv(ft(x)*kernel)
                a0=rhs(u)
                m=u+dt*.5*a0
                a1=rhs(m)
                a2=rhs(u+dt*.5*a1)
                a3=rhs(u+dt*a2)
                x=inv(ft(u+dt*(a0+2.*a1+2.*a2+a3)/6.)*kernel)
        values.append(down(x))
    z=torch.stack(values,1)
    assert z.isfinite().all() and float(z.abs().max())<25.
    return z


@torch.no_grad()
def run(root,home,j,count=48,seed=DEV):
    tick=lambda:old.data.b.clock("cuda")
    old.data.b.timecheck()
    tic=tick()
    p=CASES[j]
    x,beta,t=parameters(j,count,seed)
    sub=(2,5,14,4,2,14,6,18)[j]
    rows=[]
    for a,b,c in zip(x.split(8),beta.split(8),t.split(8)):
        z=evolve(a,b,j,sub)
        rows.append(old.gather(z,c))
    h,q,y=(torch.cat(v)for v in zip(*rows))
    fine=evolve(x[:1],beta[:1],j,2*sub)
    dy=old.rms(old.gather(fine,t[:1])[-1]-y[:1]).mean()
    path=root/(p+".npz")
    assert old.d.short.verify(h,14)
    sha=save(path,h=h.cpu().numpy(),q=q.cpu().numpy(),y=y.cpu().numpy(),age=t.cpu().numpy())
    sec=tick()-tic
    ar.put(path.with_suffix(".json"),dict(panel=p,count=count,sha=sha,seconds=sec,step=float(dy),seed=seed))
    print("dev",p,sec,float(dy),flush=True)
    print("end",j,flush=True)


def summary(root,home):
    rows=[ar.get(root/(p+".json"))for p in CASES]
    for p,v in zip(CASES,rows):assert ar.stamp(root/(p+".npz"))==v["sha"]
    table(root/"checks.csv",rows)
    print("check",ar.stamp(root/"checks.csv"),flush=True)
    archive(home,root,["checks.csv"],"pack204_")


if __name__=="__main__":
    name,path,i,*args=sys.argv[1:]
    if i=="summary":summary(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i),*map(int,args))
