"""Transport compatible wavelets by a shared, refracted travel coordinate.

Given one small array fit path parameters by quadrature. The model has
a near/far arrival and two quadratures for a source with bounded duration.
Use an angular marginal likelihood after integrating their amplitudes,
overall gain and arbitrary scalar offset. Phase advance to the hidden
center is determined by the *same* path. Several different directions
can remain probable and predict incompatible signed changes.
"""
import math
import torch
from inverse29.physics import geometry


def structure(n,device):
    u=torch.quasirandom.SobolEngine(12,scramble=True,seed=76915619).draw(n)
    u=u.double().to(device)
    orient=u[:,0]
    side=(orient>.79).double()
    sign=torch.where((orient<.09)|(orient>.895),-1.,1.)
    depth=torch.where(u[:,1]<.40,14.4,torch.where(u[:,1]<.80,24.,11.+20.*u[:,2]))
    center=torch.where(u[:,3]<.42,.6,10.)*(2.*u[:,4]-1.)
    # Speeds relative to the source distance, in grid units per step.
    mean=1.45*(2.08**u[:,5])
    local=mean+.6*(-.45+2.2*u[:,6])
    avg=mean*depth*(.042/1.44)
    speed=local*depth*(.042/1.44)
    scatter=.15+u[:,7]*.94
    time=14.5+10.*u[:,8]
    levels=u.new_tensor([4.5,5.75,7.5,10.25,14.])
    peak=levels[torch.floor(u[:,9]*len(levels)).long()]
    omega=peak*(.042*2.*math.pi)*(.89+.22*u[:,10])
    width=.25+.27*u[:,11]
    return torch.stack((depth,center,avg,speed,omega,width,time,scatter,side,sign),1)


def design(q,grid,reverse=False,flat=False):
    depth,center,avg,speed,omega,width,time,scatter,side,sign=q.split(1,1)
    x,y,t=grid.T
    a=(1.-side)*x+side*y
    b=sign*(side*x+(1.-side)*y)
    r0=(center.square()+depth.square()).sqrt()
    r=((a-center).square()+(b+depth).square()).sqrt()
    bend=(r-r0)/speed
    delay=(bend*(1.-.32*(speed/avg-1.)*b/depth))
    if flat:delay=(b-center*a/depth)/speed
    arrival=r0/avg+(2.*math.pi/omega)-time
    # Simple filtered pulse and spatial averaging correction.
    def wave(arg):
        env=torch.exp(-.5*(arg*width).square())
        return torch.stack((env*arg.cos(),env*arg.sin()),1)
    amp=(b+depth)/r*(r0/r).sqrt()
    k=omega/speed
    amp*=torch.sinc(.5/math.pi*k*(a-center)/r)*torch.sinc(.5/math.pi*k*(b+depth)/r)
    path=delay+arrival
    neg=wave((path+t)*omega)
    pos=wave((path-t)*omega)
    alternate=wave((-delay+arrival-t)*omega)
    out=pos if not reverse else neg
    ghost=alternate if not reverse else wave((-delay+arrival+t)*omega)
    # The second path permits weak backscatter. Both signals are
    # passed through the same readout aperture.
    return torch.cat((out*amp[:,None],ghost*(.17*scatter)[:,None]),1)


def init(mode,n,device,flat=False):
    params=structure(n,device)
    grid=torch.tensor(geometry(mode),device=device)
    grid[:,:2]-=9.5
    cols=[]
    for q in params.split(4096):
        v=design(q,grid,flat=flat)
        alt=design(q,grid,True,flat)
        y=v[:,:,:75]
        z=y-y.mean(2,keepdim=True)
        # Diffuse arrivals retain a higher relative unexplained variance.
        noise=.035+.12*q[:,7:8]
        gram=z@z.transpose(1,2)+torch.eye(4,device=device)[None]*noise[:,:,None]
        chol=torch.linalg.cholesky(gram)
        W=torch.linalg.solve_triangular(chol,torch.eye(4,device=device,dtype=chol.dtype).expand_as(chol),upper=False)
        work=W@z
        real=W@(v[:,:,75:91]-v[:,:,91:])
        fake=W@(alt[:,:,75:91]-alt[:,:,91:])
        det=2.*chol.diagonal(dim1=1,dim2=2).log().sum(1)-4.*noise[:,0].log()
        cols.append((work,real,fake,det))
    U,V,A,d=[torch.cat(z,0)for z in zip(*cols)]
    return U.flatten(0,1).T.contiguous(),V,A,d,params


def posterior(x,bank,temperature=.53):
    U,V,A,d,params=bank
    z=x.double()-x.double().mean(1,keepdim=True)
    h=z.norm(dim=1,keepdim=True).clamp_min(1.e-20)
    a=((z/h)@U).reshape(len(z),-1,4)
    fit=a.square().sum(2)
    log=-.5*(d[None]+74.*(1.-fit).clamp_min(1.e-8).log())
    logits=temperature*log
    w=logits.softmax(1)
    evidence=logits.logsumexp(1,keepdim=True)-math.log(len(params))
    peak=fit.amax(1,keepdim=True)
    post=w@params
    variance=(w@params.square()-post.square()).clamp_min(0.)
    u=(w[:,:,None]*a).flatten(1)
    mean=u@V.flatten(0,1)*h
    backwards=u@A.flatten(0,1)*h
    b2=w.square().sum(1,keepdim=True)
    return mean,backwards,torch.cat([peak,evidence,b2,post,variance],1)
