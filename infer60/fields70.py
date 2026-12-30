"""Numerical source panels. Use published H53 integrators with longer rollouts.

Raw trajectories and all perturbations exist only on the compute node.
The three roles are independent entire simulations, not masked splits.
"""
import sys,math
from pathlib import Path
import torch
import numpy as np
from reach53.budget import configure,clock
from reach53 import medium_source as ms,archive as ar
from reach53.simulation import Solver,velocity,diffuse,roll
from .registry import save
from .world69 import locations

RUN="fields70a"
KINDS=("Scatter","Maze","Interface","Cloud","Active","Wall")
ROLES=("fit","choose","dev")
STRIDES=((1,2,3,5,7,9,12,16),(1,2,3,4,5,6,7,8))
SIDE=160
N=40
COPIES=64
BANDS=2
GAPS=(14,4)


class Medium(Solver):
    def wavefield(self,kind,stride):
        """Acoustic wave with variable pressure flux, reflective walls and loss."""
        assert kind in range(3)
        random=self.random
        den0=random(.7,1.2)
        den1=random(.42,2.9)
        speed0=random(.21,.34)
        speed1=random(.115,.345)
        n=self.n
        def ramp(axis):return (axis/self.side-.5)
        if kind==2:
            angle=random(-torch.pi,torch.pi)
            patch=(ramp(self.x)*angle.cos()+ramp(self.y)*angle.sin())>random(-.30,.30)
        else:
            patch=torch.zeros((n,self.side,self.side),device=self.device,dtype=torch.bool)
            for _ in range(12):patch|=self.ellipse()<random(2.,25.)
        wall=torch.zeros_like(patch)
        if kind==1:
            side=random(10.,33.)
            # Piecewise barriers with openings, plus unmeasured random roughness.
            ox,oy=random(0.,self.side),random(0.,self.side)
            x,y=self.x+ox,self.y+oy
            for a,b in ((x,y),(y,x)):
                bar=(a%side)<random(.9,4.1)
                i,j=(a/side).floor(),(b/side).floor()
                key=(13.51*i+17.792*j+random(-9.,9.)).sin()
                wall|=bar&(key<random(-.1,.56))
        den=torch.where(patch,den1,den0)*(1.+.09*self.colored(random(5.,30.))).clamp(.75,1.28)
        speed=torch.where(patch,speed1,speed0)
        K=den*speed.square()
        valid=~wall
        def face(d):
            return 2.*(valid&roll(valid,-1,d))/(den+roll(den,-1,d))
        ex,ey=face(-2),face(-1)
        def op(p):
            j=ex*(roll(p,-1,-2)-p)
            l=ey*(roll(p,-1,-1)-p)
            return K*(j-roll(j,1,-2)+l-roll(l,1,-1))
        field=torch.zeros_like(den)
        width=random(1.7,9.)
        for j in range(8):
            r=self.ellipse()/width
            field+=self.gaussian()*(1.-r.square()*random(0.,1.))*(-.5*r.square()).exp()*(j<1.+random(0.,7.))
        p=field*valid
        prev=p+.5*op(p)
        damping=random(.0,.003)
        viscosity=random(.025,.36)
        arr=[]
        for j in range(126+stride*36+1):
            if j>=126 and (j-126)%stride==0:arr.append(p)
            v=p-prev
            p,prev=p+(1.-damping)*v+op(p+viscosity*v),p
        out=torch.stack(arr,1)
        assert (out*wall[:,None]).abs().max()==0. and torch.isfinite(out).all() and out.abs().max()<80.
        return out

    def tracer(self,gap=8,burn=55,mode=0):
        # Tracer in a slowly evolving divergence-free field. Antidiffusive
        # interpolation with a monotonicity limiter, periodic in both axes.
        psi=self.colored(self.random(3.,15.))
        a=self.random(.8,2.2)
        z=self.colored(self.random(1.,7.))
        p=(a*z).tanh()
        if mode==1:p=1.-(-a*z.square()).exp()
        if mode==2:p=z
        direction=self.random(-math.pi,math.pi)
        u,v=velocity(psi,-1),-velocity(psi,-2)
        amp=(u.square()+v.square()).mean((1,2),True).sqrt().clamp_min(.00001)
        speed=self.random(.3,1.55)
        u0=speed*(u/amp+.45*direction.cos())
        v0=speed*(v/amp+.45*direction.sin())
        damp=self.random(.001,.012)
        period=self.random(.001,.04)
        forcing=self.colored(self.random(1.,5.))*self.random(.0,.007)
        cells=self.side*self.side
        def advect(p,u,v,correction=None):
            x,y=self.x-u,self.y-v
            i,j=x.floor().long(),y.floor().long()
            dx,dy=x-i,y-j
            idx=torch.stack([self.side*(a%self.side)+b%self.side
                             for a,b in ((i,j),(i+1,j),(i,j+1),(i+1,j+1))],1)
            w=p.view(self.n,cells).gather(1,idx.flatten(1)).view_as(idx)
            a,b,c,d=w.unbind(1)
            q=(a+(b-a)*dx)*(1.-dy)+(c+(d-c)*dx)*dy
            if correction is not None:q=(q+correction).clamp(w.amin(1),w.amax(1))
            return q
        frames=[]
        for j in range(burn+36*gap+1):
            if j>=burn and (j-burn)%gap==0:
                frames.append(p)
            u,v=u0*(j*period).cos(),v0*(j*period).cos()
            forward=advect(p,u,v)
            back=advect(forward,-u,-v)
            q=advect(p,u,v,.5*(p-back))
            p=q+damp*diffuse(q)+forcing
        return torch.stack(frames,dim=1)

    def active(self,gap=6,burn=48,mode=0):
        # Vorticity and density on the torus, with buoyancy feedback. Each
        # step uses a spatially uniform, trajectory-specific timestep set
        # before sampling the window. Check the CFL envelope on return.
        w=self.colored(self.random(2.,7.))*.14
        theta=(self.colored(self.random(1.25,6.))*self.random(.8,4.)).tanh()
        nu=self.random(.014,.072)
        kappa=self.random(.004,.048)
        buoy=self.random(.001,.012)
        flow=self.random(.08,.4)
        state=torch.fft.rfft2(torch.stack([w,theta],1))*self.mask
        def rhs(z):
            om,t=z.unbind(1)
            psi=self.inv*om
            v1,v2,ox,oy,tx,ty=torch.fft.irfft2(torch.stack([
                self.il*psi,-self.ik*psi,self.ik*om,self.il*om,self.ik*t,self.il*t],1)).unbind(1)
            v1=v1+flow
            x,y=torch.fft.rfft2(torch.stack([v1*ox+v2*oy,v1*tx+v2*ty],1)).unbind(1)
            rate=torch.stack([buoy*self.ik*t-x-nu*self.k2*om,
                              -y-kappa*self.k2*t],1)*self.mask
            return rate,(v1.abs()+v2.abs()).amax((1,2),True)
        frames=[]
        _,u0=rhs(state)
        step=.32/(u0[:,None]+1.3)
        peak=torch.zeros_like(u0)
        for j in range(burn+36*gap+1):
            if j>=burn and (j-burn)%gap==0:
                frames.append(torch.fft.irfft2(state[:,1]))
            k1,m=rhs(state)
            peak=torch.maximum(peak,m)
            k2,_=rhs(state+step*k1)
            k3,_=rhs(state+.25*step*(k1+k2))
            state=state+step/6.*(k1+k2+4.*k3)
        self.cfl=(peak*step[:,0]).amax()
        if not self.cfl<1.:raise ArithmeticError("tracer CFL")
        return torch.stack(frames,dim=1)


def seed(role,slot,k,band):
    return 7040000000+1000000*ROLES.index(role)+10000*slot+100*k+10*band


def fields(role,slot,k,band,device):
    base=seed(role,slot,k,band)
    s=(slot+band*4)%8
    if k==5:
        # Fully dealiased, bandlimited horizontal coordinate. Resample in x
        # before selecting the old and current sites. Vertical grid untouched.
        v=ms.wall(base,device)[:N]
        n,t,h,w=v.shape
        assert h==96 and w==49
        f=torch.fft.rfft(v,dim=2)
        f[:,:,-1]*=.5
        v2=torch.fft.irfft(f,n=192,dim=2)*2.
        torch.testing.assert_close(v,v2[:,:,::2],rtol=2.e-5,atol=2.e-6)
        return v2
    step=STRIDES[int(k>=3)][s]
    sim=Medium(base,N,SIDE,device)
    if k<3:v=sim.wavefield(k,step)
    elif k==3:v=sim.tracer(step,90,s%3)
    else:v=sim.active(step,134)
    assert v.shape==(N,37,SIDE,SIDE)
    return v


def episodes(v,base,g):
    ref,q,ix,iy=locations(g)
    loc=torch.as_tensor(np.concatenate((ref,q)),device=v.device)
    n,t,h,w=v.shape
    assert n==N and h>116 and w>36
    device=v.device
    gen=torch.Generator(device=device).manual_seed(base)
    total=n*COPIES
    rand=lambda:torch.rand((total,1),device=device,generator=gen)
    draw=lambda a:torch.randint(a,(total,1),device=device,generator=gen)
    pos=draw(h)
    width=draw(w-36)+18 if w==49 else draw(w)
    x=(pos+loc[:,0]*(2*draw(2)-1))%h
    y=(width+loc[:,1]*(2*draw(2)-1))%w
    if w==49:
        stride=1+draw(8)
        initial=torch.floor(rand()*(t-36*stride)).long()
    else:
        stride=torch.ones_like(pos)
        initial=torch.zeros_like(pos)
    end=28+draw(9)
    times=loc[:,2].expand(total,-1).clone()
    times[:,len(ref):]+=end
    times=initial+stride*times
    assert times.min()>=0 and times.max()<t
    ids=torch.arange(n,device=device).repeat_interleave(COPIES)[:,None]
    raw=v[ids,times,x,y]
    # A global unit and sign per episode. No panel or timestep is exposed.
    raw=raw*((rand()-.5).sign()*(6.*rand()-3.).exp())
    cur=raw[:,len(ref):]
    tgt=cur[:,torch.tensor(iy,device=device)]
    noise=raw[:,:len(ref)].std(1,keepdim=True)*(rand()<.33)*(rand()*8.-14.).exp()
    seen=raw[:,:-32]
    z=seen+noise*torch.randn(seen.shape,generator=gen,device=device)
    return dict(h=z[:,:len(ref)],q=z[:,len(ref):],y=tgt[:,1]-tgt[:,0])


def path(home,role,slot,k,band):
    return home/RUN/role/str(slot)/(KINDS[k]+"_"+str(band))


@torch.no_grad()
def run(home,slot,device="cuda",roles=ROLES):
    configure()
    assert slot in range(8) and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    for role in roles:
        docs=[]
        for band in range(BANDS if role!="dev"else 1):
            for k in range(len(KINDS)):
                f=path(home,role,slot,k,band)
                p=f.with_suffix(".json")
                base=seed(role,slot,k,band)
                if not p.exists():
                    start=clock(device)
                    v=fields(role,slot,k,band,device)
                    assert v.isfinite().all()and v.abs().max()<200.
                    out={}
                    for j,g in enumerate(GAPS):
                        z=episodes(v,base+j+1,g)
                        for key,x in z.items():out[key+str(g)]=x.contiguous().cpu().numpy()
                    del v
                    h=save(f.with_suffix(".npz"),**out)
                    ar.put(p,dict(role=role,slot=slot,kind=KINDS[k],band=band,n=N,copies=COPIES,
                               seed=base,sha=h,seconds=clock(device)-start))
                d=ar.get(p)
                assert d["seed"]==base and d["sha"]==ar.stamp(f.with_suffix(".npz"))
                docs.append(d)
                print("complete",slot,role,k,band,round(d["seconds"],3),flush=True)
        ar.put(home/RUN/role/str(slot)/"proof.json",docs)
    print("end",slot,flush=True)


if __name__=="__main__":
    name,slot,home=sys.argv[1:4]
    assert name==RUN
    run(Path(home),int(slot),roles=tuple(sys.argv[4:])or ROLES)
