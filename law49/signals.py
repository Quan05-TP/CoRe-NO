"""Emit an equal-size source and exact simulator-family tags for all arms."""
import math
import torch
from aperture47 import signals as H
from interval46 import simulate as S


def waves(grid,seed,n,kind):
    x,y,t=grid
    rng=torch.Generator(device=x.device).manual_seed(seed)
    def un(a=0.,b=1.,k=1):
        return torch.rand(n,k,device=x.device,generator=rng)*(b-a)+a
    def norm(k=1):return torch.randn(n,k,device=x.device,generator=rng)
    def log(a,b):return un(math.log(a),math.log(b)).exp()
    def phi():return un(-math.pi,math.pi)
    x=x[None]*log(.61,1.59)
    y=y[None]*log(.61,1.59)
    t=t[None]
    if kind<4:
        # A finite wave packet with orientation and propagation phase
        # coupled across distance. Random modal density, bandwidth,
        # inhomogeneous wave illumination and measurement uncertainty.
        upper=log(.35,5.8)
        rate=log(.32,3.3)
        width=un(.15,1.)
        fall=log(.08,3.6)
        center=phi()
        spread=log(.05,2.7)
        mix=log(.035,1.4)
        field=0.
        for j in range(24):
            th=phi()if kind in (0,1)else center+spread*norm()
            q=x*th.cos()+y*th.sin()
            k=1.-width*un()**fall
            elev=(1.-un(-1.,1.).square()).sqrt()if kind!=3 else 1.
            z=upper*k**(.5 if kind==3 else 1.)*elev*q-rate*k*t+phi()
            if kind==1:z=z+.028*norm()*(x*x+y*y)*k
            field=field+norm()*z.sin()
        field=field*.265
        if kind in (2,3):
            q=x*center.cos()+y*center.sin()
            width=log(.14,2.)
            tau=q*upper-rate*t*(2. if kind==3 else 1.)+norm()*3.
            field=field*(mix+torch.exp(-.5*(width*tau).square()))
        field=field*torch.exp(-log(.0003,.16)*t)
    else:
        # Multiscale active filaments. Latent state controls relative
        # stiffness of the translating channel and independently
        # renewed shape. Independent draws of all temporal innovations.
        ang=phi()
        q=x*ang.cos()+y*ang.sin()
        r=-x*ang.sin()+y*ang.cos()
        length=log(.025,.66)
        a=log(.55,1.9)
        shift=log(.015,1.2)
        c=log(.03,1.6)
        shear=un(-.085,.085)
        turn=un(-.018,.018)
        gridtime=(grid[2]+2.).long()
        u=q*length-t*shift*(1.+shear*r)+turn*r*r*length
        v=r*length*a
        z=0.
        static=0.
        for j in range(18):
            angle=phi()
            freq=log(.6,1.75)
            delta=(u*angle.cos()+v*angle.sin())*freq
            eps=norm(5).index_select(1,gridtime)
            if kind in (5,6,7):f=delta+phi()+c*eps
            else:f=delta+phi()+c*t*norm()*.7
            z=z+norm()*f.sin()
            static=static+norm()*((q*angle.cos()+r*angle.sin())*length*freq+phi()).sin()
        z=z/3.;static=static/3.
        slope=log(.75,7.)
        baseline=norm()*.45
        if kind in (4,5):field=z
        elif kind in (6,8):field=torch.tanh(slope*(z+baseline))
        else:field=1.-torch.exp(-slope*(z+baseline).square())
        if kind in (6,7):
            # Curvilinear fronts on a slower static background.
            field=field*(.3+1.4*(static+baseline).sigmoid())
        field=field+static*log(.001,2.)+norm()*r*.025
    v=field[:,:75]
    obs=v+norm(75)*v.std(1,keepdim=True)*log(1.e-4,.055)
    dy=torch.diff(field[:,75:].reshape(n,4,16),dim=1)
    return torch.cat((obs,dy.flatten(1)),1)


@torch.no_grad()
def source(layout,device="cuda",reps=7,n=1024):
    grid=S.xyz_for(layout,device)
    rows=[]
    for i in range(reps):
        for j in range(30):
            seed=4904123+j*103+i
            if j<7:v=S.draw(grid,j,seed,n)
            elif j<15:v=H.ensemble(grid,j,seed,n)
            else:v=waves(grid,seed,n,(j-15)%10)
            rows.append(v)
    w=torch.cat(rows)
    assert w.shape==(30*reps*n,123)and torch.isfinite(w).all()
    return w
