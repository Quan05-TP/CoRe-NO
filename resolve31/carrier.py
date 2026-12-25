"""Unknown spatial period and phase from sparse exterior time differences.

Generate boundary-driven solutions with random incident and scattering
directions. In each source history all components share the driving
frequency. At inference the common clock is constrained by the observed
second-order difference recurrence, and depth is constrained by every
pair of measured faces. No material, source frequency or aperture is
assumed known. We include both traveling and counterpropagating waves.
"""
import torch
import math
from inverse29.generators import Draw
from inverse29.physics import geometry
from escape30.curriculum import exact
from . import boundary


class Guide(Draw):
    def draw(self,n):
        q=self.span
        d=self.sign(n)
        slope=self.unit(n)<.16
        x=torch.where(slope,self.y,self.x)
        y=torch.where(slope,self.x,self.y)*d
        k=q(n,math.log(.29),math.log(2.22)).exp()
        speed=q(n,.126,.96)
        phase=q(n,0.,math.tau)
        pulse=q(n,-26.,11.)
        sigma=q(n,2.1,26.)
        rho=q(n,.033,1.15)
        tilt=q(n,-.25,.25)
        ratio=q(n,.49,1.36)
        u=x*ratio
        coord=y+tilt*u
        spread=q(n,-.04,.04)
        carrier=k*(coord+spread*(u.square()*.22+y.square()*.27))+phase
        motion=speed*k*self.t*(1.+self.steps*q(n,.1,.47))
        path=coord/speed+q(n,-.1,.1)*x
        active=self.unit(n)<.52
        width=torch.exp(-.5*((self.t-pulse-path)/sigma).square())
        envelope=torch.where(active,.07+.93*width,torch.ones_like(width))
        f=torch.cos(carrier-motion)
        mix=1.+self.types*q(n,.08,.47)
        power=0.
        for j in range(8):
            angle=q(n,-math.pi,math.pi)
            w=k*(1.+.17*self.normal(n))
            out=w*(u*torch.cos(angle)+y*torch.sin(angle))
            if j<4:
                c=q(n,-8.,8.)
                h=q(n,-8.,8.)
                r=torch.hypot((u-c),y-h)
                out=w*r
                atten=(3.+r).rsqrt()
            else:
                atten=.24
            power=power+atten*self.normal(n)*torch.cos(out+q(n,0.,math.tau)-motion)
        # A smooth mode profile, finite coherence and local resonances.
        profile=1.+q(n,.0,.4)*torch.cos(u*q(n,.09,.47)+q(n,-1.,1.))
        value=envelope*(profile*f+mix*power*rho)
        return self.observe(value,q(n,.02,.41),q(n,-.06,.06),q(n,-8.,-3.).exp())


@torch.no_grad()
def generate(mode,n,device,seed):
    with exact():
        engine=Guide(mode,device,seed)
        z=torch.empty(n,4,235,device=device)
        for p in z.split(768):p.copy_(engine.draw(len(p)))
        assert torch.isfinite(z).all() and z.abs().max()<10.
        return z


def init(mode,device,count=16384):
    # A quadrature over plane wave dispersions. Each component is
    # a local forward mode accompanied by one counter-traveling mode.
    g=torch.as_tensor(geometry(mode),device=device,dtype=torch.double)
    z=torch.quasirandom.SobolEngine(9,scramble=True,seed=315071).draw(count,dtype=torch.double)
    z=z.to(device)
    a,b,c,d,e,f,p,u,h=z.split(1,1)
    freq=.07+1.83*a.square()
    k=.26+2.4*b
    direction=(c>.16).double()
    w=(d-.5)*.64
    turn=torch.where(e<.88,1.,-1.)
    aspect=.45+1.13*f
    n=.012+.36*p.square()
    shape=.029*(u-.5)
    width=.06+1.1*h.pow(2.)
    x,y,t=g.T
    x=x-9.5
    y=y-9.5
    U=aspect*(direction*x+(1.-direction)*y)
    V=turn*((1.-direction)*x+direction*y)
    phase=k*(V+w*U+shape*(U.square()+V.square()))
    def waves(phase):
        return torch.stack((torch.cos(phase),torch.sin(phase)),1)
    v=torch.cat((waves(phase-freq*t),waves(phase+freq*t)*width[:,:,None]),1)
    a=v[:,:,:75]
    a=a-a.mean(2,keepdim=True)
    target=v[:,:,75:91]-v[:,:,91:]
    mat=a@a.transpose(1,2)+torch.eye(4,device=device)[None]*n.square()[:,:,None]
    L=torch.linalg.cholesky(mat)
    q=torch.linalg.solve_triangular(L,a,upper=False)
    r=torch.linalg.solve_triangular(L,target,upper=False)
    det=L.diagonal(dim1=1,dim2=2).log().sum(1)-4.*n.flatten().log()
    idx=boundary.layout(mode)[0]
    return q.flatten(0,1).T.contiguous(),r.flatten(0,1),det,freq.flatten(),idx.to(device).flatten()


def predict(x,bank):
    u,r,det,freq,idx=bank
    v=x.double()-x.double().mean(1,keepdim=True)
    scale=v.norm(dim=1,keepdim=True).clamp_min(1.e-20)
    shape=v/scale
    h=shape.index_select(1,idx).reshape(-1,16,4)
    diff=torch.diff(h,dim=2)
    a=diff[:,:,0]+diff[:,:,2]
    b=2.*diff[:,:,1]
    t=(a*b).sum(1,keepdim=True)/b.square().sum(1,keepdim=True).clamp_min(1.e-14)
    om=t.clamp(-1.,1.).acos()
    miss=(a-t.clamp(-1.,1.)*b).square().sum(1,keepdim=True)/diff.square().sum((1,2))[:,None].clamp_min(1.e-12)
    # Profile amplitude and constant scalar offset out independently.
    q=(shape@u).view(len(v),-1,4)
    fit=q.square().sum(2)
    mass=-37.*(1.-fit).clamp_min(1.e-10).log()-det[None]
    likelihood=.51*mass-.48*(freq[None]-om).square()/(.004+miss)
    w=likelihood.softmax(1)
    mean=(w[:,:,None]*q).flatten(1)@r*scale
    quality=torch.cat((fit.max(1,keepdim=True).values,om,miss.sqrt(),
                   w.square().sum(1,keepdim=True),mass.amax(1,keepdim=True)),1)
    return torch.cat([mean,quality],1)


def collect(x,bank):
    return torch.cat([predict(v,bank) for v in x.split(192)])
