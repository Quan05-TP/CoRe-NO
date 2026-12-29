"""Synthetic environments for exterior-only risk and action transfer.

No benchmark data, benchmark parameters or inferred held labels. An extra
set of matched fields inserts barriers, high contrast and persistent forcing.
"""
from pathlib import Path
import sys,io
import torch
import numpy as np
from . import archive as ar
from .aperture_source import numerical,analytic,WIDTH
from .aperture import GAPS
from .budget import configure
from .simulation import Solver,roll
from .evaluate import await_fit

BLOCKS=16
BATCH=64
REPEAT=24
SLOTS=8
COUNT=BLOCKS*BATCH*REPEAT*3
REGIMES=("Scattered","Screened","Tracer","Driven","Slow","Plumes","Packet","Rolls")


class Environment(Solver):
    def obstacle(self,gap,mode):
        # Reflecting baffles are resolved by zero normal flux. Alternate
        # open ports and discontinuous transmission.
        n=self.n
        r=self.random
        c0=r(.15,.39)
        length=r(4.,16.)
        medium=self.colored(length)
        slope=self.colored(r(2.,6.))
        flag=medium>.25
        den=torch.where(flag,r(.65,1.6),r(1.,2.1))
        c=torch.where(flag,c0*r(.5,1.4),c0).clamp(.06,.395)
        o=torch.zeros_like(c,dtype=torch.bool)
        if mode:
            for x,y in ((self.x,self.y),(self.y,self.x)):
                spacing=r(11.,41.)
                gate=(x+r(0,self.side))%spacing<r(1.,3.2)
                surround=(y+r(0,self.side))%(spacing*r(1.,2.))>spacing*r(.17,.62)
                o=o|(gate&surround)
            o=o&(slope<r(.45,2.1))
        inv=~o
        def face(axis):return 2.*(inv&roll(inv,-1,axis))/(den+roll(den,-1,axis))
        ax,ay=face(-2),face(-1)
        K=den*c.square()
        def step(a):
            u=ax*(roll(a,-1,-2)-a)
            v=ay*(roll(a,-1,-1)-a)
            return K*(u-roll(u,1,-2)+v-roll(v,1,-1))
        p=0.
        for _ in range(7):
            p=p+self.gaussian()*(-.5*(self.ellipse()/r(1.1,8.3)).square()).exp()
        p=inv*(p+r(0.,.15)*self.colored(r(.6,3.)))
        last=p+.5*step(p)
        damp=r(0.,.007)
        frames=[]
        for j in range(100+gap*8+1):
            if j>=100 and (j-100)%gap==0:frames.append(p)
            p,last=p+(1.-damp)*(p-last)+step(p),p
        a=torch.stack(frames,1)
        assert (a*o[:,None]).abs().max()==0.
        return a

    def thermal(self,gap,mode):
        # Periodic Boussinesq anomalies in a background temperature
        # gradient. Gradient and stratification vary between trajectories.
        r=self.random
        length=r(2.,9.)
        t0=self.colored(length)
        shade=r(.15,1.4)
        anomaly=(shade*t0).tanh() if mode else .4*t0
        w0=self.colored(r(2.,16.))*r(.012,.055)
        flow=r(-.15,.15)
        nu=r(.006,.055)
        kappa=r(.002,.045)
        beta=r(.003,.039)
        grad=r(.015,.17)
        step=.16
        f=self.mask
        state=torch.fft.rfft2(torch.stack([w0,anomaly],1))*f
        def rhs(z):
            w,t=z.unbind(1)
            psi=self.inv*w
            u,v,ox,oy,tx,ty=torch.fft.irfft2(torch.stack([
                self.il*psi,-self.ik*psi,self.ik*w,self.il*w,self.ik*t,self.il*t],1)).unbind(1)
            u=u+flow
            a,b=torch.fft.rfft2(torch.stack([u*ox+v*oy,u*tx+v*ty],1)).unbind(1)
            wt=beta*self.ik*t-a-nu*self.k2*w
            tt=-grad*self.ik*psi-b-kappa*self.k2*t
            return torch.stack((wt,tt),1)*f,(u.abs()+v.abs()).amax((1,2),True)
        initial=rhs(state)[1]
        dt=step/(1.+initial[:,None])
        peak=0.
        frames=[]
        # Use anomaly as the target, randomly add an independent static
        # background at observation time. Stationary gradients do not
        # directly encode the hidden dynamic increment.
        stationary=(self.colored(r(14.,32.))*r(0.,1.8))*(r()>.4)
        for j in range(65+gap*8+1):
            if j>=65 and (j-65)%gap==0:
                frames.append(torch.fft.irfft2(state[:,1])+stationary)
            a,u=rhs(state)
            peak=torch.maximum(u,peak)if j else u
            b,_=rhs(state+dt*a)
            c,_=rhs(state+.25*dt*(a+b))
            state=state+dt/6.*(a+b+4.*c)
        assert float((peak*dt[:,0]).max())<1.
        return torch.stack(frames,1)


def simulate(i,slot,n,z,device):
    env=Environment(z,n,128,device)
    mode=(slot+i//8)%4
    kind=i%8
    if kind<2:q=env.obstacle((3,6,10,15)[mode],kind)
    elif kind==2:q=env.tracer((1,3,5,8)[mode],38,slot%3)
    elif kind==3:q=env.active((3,8,12,18)[mode],50)
    elif kind<6:q=env.thermal((2,6,13,22)[mode],kind-4)
    else:return
    assert q.ndim==4 and q.shape[0]==n and torch.isfinite(q).all()and q.abs().max()<150
    return q


@torch.no_grad()
def generate(stage,slot,device="cuda",n=BATCH,repeats=REPEAT,blocks=BLOCKS):
    assert stage in (0,1,2)and slot in range(SLOTS)
    root=2013000000+1000000*stage+100000*slot
    data=[]
    for i in range(blocks):
        seed=root+200*i
        field=simulate(i,slot,n,seed,device)
        for j,g in enumerate(GAPS):
            z=seed+10+40*j
            if field is None:
                kind=(2*slot+j+i//8+stage)%7 if i%8==6 else 13+(j+slot+stage+i//8)%2
                a=analytic(g,kind,n*repeats,z,device)
            else:a=numerical(field,g,z,repeats)
            data.append(a)
    table=torch.cat(data)
    assert table.shape==(blocks*n*repeats*3,WIDTH) and torch.isfinite(table).all()
    return table


def run(folder,slot,prior):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=6000)
    torch.cuda.set_per_process_memory_fraction(.49)
    for stage in (0,1,2):
        f=folder/f"trial{stage}_{slot}.npy"
        doc=f.with_suffix(".json")
        if not doc.is_file():
            table=generate(stage,slot)
            raw=io.BytesIO()
            np.save(raw,table.cpu().numpy(),allow_pickle=False)
            ar.write(f,raw.getvalue())
            ar.put(doc,dict(sha=ar.stamp(f),stage=stage,slot=slot,count=COUNT,groups=REGIMES))
            del table,raw
        m=ar.get(doc)
        assert m["sha"]==ar.stamp(f)and (m["count"],m["stage"],m["slot"])==(COUNT,stage,slot)
        print("bank",stage,slot,m["count"],m["sha"],flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
