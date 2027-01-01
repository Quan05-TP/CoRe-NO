"""H193. Finite differences on a twice-resolved mesh, independent of the inverse."""
from pathlib import Path
import numpy as np,torch,sys,time
from . import prepare188 as d,report150 as r,bases189 as data
from .registry import ar,table,save
from .design80 import ctr,rms
from .report69 import archive
CASES=("Drift","Flux","Source","Mixture","Saturation","Sine","Switch","Hidden")
D=torch.float64
N=128
GPU="cuda"
DEV=19324103
GRID=256


def parameters(index,count,seed):
    generator=torch.Generator(device=GPU).manual_seed(seed+index*42013)
    unif=lambda *s:torch.rand(*s,generator=generator,device=GPU,dtype=D)
    rand=lambda *s:torch.randn(*s,generator=generator,device=GPU,dtype=D)
    angle=unif(count)*np.pi*2.
    a,b=.35+.55*unif(count),.11+.17*unif(count)
    co,si=angle.cos(),angle.sin()
    dx=a*co.square()+b*si.square()
    dy=a*si.square()+b*co.square()
    cross=2.*(a-b)*si*co
    speed=.35+1.40*unif(count)
    turn=unif(count)*np.pi*2.
    drift=speed[:,None]*torch.stack([turn.cos(),turn.sin()],1)
    flux=(unif(count,2)-.5)*1.25
    if index not in (1,3,4,5):flux.zero_()
    source=.025+.045*unif(count)
    if index not in (2,3,5):source.zero_()
    law=torch.stack((dx,dy,cross,*drift.unbind(1),*flux.unbind(1),source),1)
    time=unif(count,6).argsort(1)[:,:2]+13
    xy=(torch.arange(GRID,device=GPU,dtype=D)-.5)*.5-64.
    w=torch.arange(1,6,device=GPU,dtype=D)
    phase=xy[:,None]*w*(np.pi/64.)
    basis=torch.cat((torch.ones_like(xy[:,None]),phase.cos(),phase.sin()),1)
    modes=torch.cat((w[:1]*0.,w,w))
    power=modes.square()[None]+modes.square()[:,None]
    kernel=torch.exp(-(.16+.28*unif(count,1,1))*power)
    coef=kernel*rand(count,11,11)
    coef[:,0,0]=0.
    u=basis@coef@basis.T
    u=u/u.square().mean((1,2),keepdim=True).sqrt()*.75+.25*(2.*unif(count,1,1)-1.)
    return u,law,time


def evolve(u,law,kind,subdiv=32):
    dx,dy,cross,vx,vy,fx,fy,a=law[:,:,None,None].unbind(1)
    # The stencil spacing is one half of a measured cell.
    def d1(x,i):
        r=lambda k:torch.roll(x,k,i)
        return ((r(-1)-r(1))*8.+(r(2)-r(-2)))/6.
    def d2(x,i):
        r=lambda k:torch.roll(x,k,i)
        return (16.*(r(1)+r(-1))-30.*x-(r(2)+r(-2)))/3.
    def change(z,sign):
        grad=d1(z,1)
        q=dx*d2(z,1)+dy*d2(z,2)+cross*d1(grad,2)
        q=q-sign*(vx*grad+vy*d1(z,2))
        if kind in (1,3,4,5):
            h=z.square()*.5
            if kind==4:h=h/(1.+.12*z.square())
            q=q-fx*d1(z.sin()if kind==5 else h,1)-fy*d1(h,2)
        if kind in (2,3,5):
            q=q+a*((1.7*z).tanh()-z if kind==5 else z-z**3)
        return q
    def coarse(z):return z.reshape(-1,N,2,N,2).mean((2,4))
    frames=[coarse(u)]
    dt=1./subdiv
    for frame in range(1,19):
        sign=-1. if kind==6 and frame>10 else 1.
        for _ in range(subdiv):
            v=u+dt*change(u,sign)
            v=.75*u+.25*(v+dt*change(v,sign))
            u=(1./3.)*u+(2./3.)*(v+dt*change(v,sign))
        frames.append(coarse(u))
    z=torch.stack(frames,1)
    assert z.isfinite().all()and z.abs().max()<10
    return z


def gather(z,clock):
    batch=torch.arange(len(z),device=z.device)[:,None,None]
    def at(addr,time):
        x,y,t=torch.as_tensor(addr,device=z.device).T
        return z[batch,time[...,None]+t,x+N//2,y+N//2]
    h=at(d.layout(N)[0],clock[:,:1]*0)
    q=at(d.short.l.array(14)[0],clock)
    ref=at(d.short.l.TARGET,clock)
    return h[:,0].float(),q.float(),ref[:,:,16:]-ref[:,:,:16]


@torch.no_grad()
def run(root,home,j,count=32,seed=DEV):
    tick=lambda:data.b.clock("cuda")
    data.b.timecheck()
    p=CASES[j]
    u,law,clock=parameters(j,count,seed)
    tic=tick()
    arrays=[]
    for x,l,t in zip(u.split(8),law.split(8),clock.split(8)):
        z=evolve(x,l,j)
        arrays.append(gather(z,t))
    h,q,y=(torch.cat(s)for s in zip(*arrays))
    assert h.shape==(count,4060) and q.shape==(count,2,75)and y.shape==(count,2,16)
    assert d.short.verify(h,14)
    clean=save(root/(p+"_input.npz"),h=h.cpu().numpy(),q=q.cpu().numpy())
    lower=0.
    if j==7:
        # A last-time hidden source with identically zero exterior support.
        # The two requests are separate counterfactuals, not consecutive frames.
        v=torch.arange(16,device=y.device,dtype=y.dtype)-7.5
        v=(v/rms(v))*.025
        y=torch.stack((y+v,y-v),2)
        lower=float(rms(ctr(y[:,:,0]-y[:,:,1])).mean()/2.)
        assert abs(lower-.025)<1.e-10
    ans=save(root/(p+"_response.npz"),y=y.cpu().numpy(),clock=clock.cpu().numpy(),law=law.cpu().numpy())
    sec=tick()-tic
    test=evolve(u[:1],law[:1],j,64)
    _,_,twice=gather(test,clock[:1])
    org=y[:1].mean(2)if j==7 else y[:1]
    delta=float(rms(twice-org).mean())
    ar.put(root/(p+".json"),dict(panel=p,count=count,seed=seed,input=clean,response=ans,
             half_dt=delta,lower=lower,seconds=sec))
    print("cost",p,sec,delta,flush=True)
    print("end",j,flush=True)


def summary(root,home):
    rows=[ar.get(root/(p+".json"))for p in CASES]
    for row in rows:
        p=row["panel"]
        assert ar.stamp(root/(p+"_input.npz"))==row["input"]
        assert ar.stamp(root/(p+"_response.npz"))==row["response"]
    table(root/"checks.csv",rows)
    print("complete",ar.stamp(root/"checks.csv"))
    archive(home,root,["checks.csv"],"pack193_")


if __name__=="__main__":
    name,path,slot,*opts=sys.argv[1:]
    if slot=="summary":summary(Path(name),Path(path))
    else:run(Path(name),Path(path),int(slot),*map(int,opts))
