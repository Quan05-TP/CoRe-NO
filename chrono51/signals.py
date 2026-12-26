"""Balanced prior over propagation and innovations without using test files."""
import math
import torch
from aperture47 import signals as H
from interval46 import simulate as S
from law49 import signals as L

TOTAL=2150400


def flow(grid,seed,n,kind):
    """Four scales with stationary stochastic transport of independent modes.

    Conditional on the coefficients, an innovation-only movie is exchangeable
    even when its static background is unknown. The other movies use an AR
    coefficient depending on spatial frequency, plus a random phase velocity.
    """
    x,y,t=grid
    rng=torch.Generator(device=x.device).manual_seed(seed)
    def un(a=0.,b=1.,k=1):
        return torch.rand(n,k,device=x.device,generator=rng)*(b-a)+a
    def norm(k=1):return torch.randn(n,k,device=x.device,generator=rng)
    def log(a,b):return un(math.log(a),math.log(b)).exp()
    phi=un(-math.pi,math.pi)
    q=x*phi.cos()+y*phi.sin()
    r=(y*phi.cos()-x*phi.sin())*log(.35,2.8)
    power=un(.05,1.35)
    length=log(.054,.78)
    speed=norm()*log(.023,1.75)
    diffusivity=log(.001,1.7)
    j=(grid[2]+2.).long()
    decay=log(.001,1.)
    latent=0.
    for m in range(16):
        k=length*(2.**(m%4-1))
        a=un(-math.pi,math.pi)
        w=k*(q*a.cos()+r*a.sin())
        if kind>=2:w=w-t*k*speed*a.cos()
        rho=torch.zeros_like(k)if kind<2 else (-decay-diffusivity*k.square()).exp()
        # Stationary initialization, equal marginal variance at every time.
        amp=(1.-rho.square()).clamp_min(0.).sqrt()
        def ar():
            z=norm(5)
            seq=[z[:,:1]]
            for h in range(1,5):seq.append(seq[-1]*rho+amp*z[:,h:h+1])
            return torch.cat(seq,1).index_select(1,j)
        latent=latent+(ar()*w.cos()+ar()*w.sin())*torch.exp(-power*(m%4)*math.log(2.))
    latent=latent*.39
    if kind in (1,3):
        z=(latent+norm()*1.1)*log(.5,4.)
        latent=torch.where(un()<.5,z.tanh(),torch.exp(-z.square()))
    background=(norm()*r*.1+norm()*(q*log(.07,.75)+norm()).cos())*log(.01,2.7)
    field=background+latent
    # An independent per-sensor scale does not privilege any frame.
    obs=field[:,:75]+norm(75)*log(.0001,.035)
    target=field[:,75:].reshape(n,4,16).diff(dim=1)
    return torch.cat((obs,target.flatten(1)),1)


@torch.no_grad()
def source(layout,device="cuda",reps=7,n=10240):
    grid=S.xyz_for(layout,device)
    rows=[]
    for i in range(reps):
        for j in range(30):
            seed=5104123+j*103+i
            if j<7:v=S.draw(grid,j,seed,n)
            elif j<15:v=H.ensemble(grid,j,seed,n)
            elif j<25:v=L.waves(grid,seed,n,j-15)
            else:v=flow(grid,seed,n,(j-25)%4)
            rows.append(v)
    w=torch.cat(rows)
    assert w.shape==(30*reps*n,123)and torch.isfinite(w).all()
    return w
