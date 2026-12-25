"""Spatially inhomogeneous transport model on the time-difference graph.

Three directions are coupled by the same latent event. A cap approaches
a surface, broadens and draws a column from below. Learn its amplitudes
and signs jointly with competing smooth and unresolved changes. A velocity
shared between the column and the head would omit lateral spreading.
Neither axis assignment nor the location of a surface is supplied.
"""
import numpy as np
import torch
import math
from transport28.increments import graph


def draw(n,device):
    z=torch.quasirandom.SobolEngine(15,scramble=True,seed=9826371)
    u=z.draw(n,dtype=torch.float64).to(device)
    side=(u[:,0]>.84).double()
    sign=torch.where(u[:,1]>.5,1.,-1.)
    reach=3.+u[:,2]*3.6
    spread=u[:,3]*2.7
    ascent=u[:,4]*15.5-7.
    width=.65+2.1*u[:,5]
    stretch=.85+3.05*u[:,6]
    speed=.002*350.**u[:,7]
    coordinate=(u[:,8]-.5)*torch.where(u[:,9]<.5,2.1,9.2)
    tilt=(u[:,10]-.5)*.24
    shift=(u[:,11]-.5)*.48
    noise=.016*250.**u[:,12]
    cloud=.03*22.**u[:,13]
    drift=.015*8.**u[:,14]
    return torch.stack((side,sign,reach,spread,ascent,width,stretch,speed,
                        coordinate,tilt,shift,noise,cloud,drift),1)


def shape(q,site,travel,variant):
    side,sign,reach,spread,ascent,width,stretch,speed,c,tilt,shift,noise,cloud,drift=q.split(1,1)
    x,y,t=site.T
    a=(1.-side)*x+side*y
    b=sign*(side*x+(1.-side)*y)
    z=t*speed*travel
    if variant=="Frozen":z=z*0.
    mid=reach-torch.nn.functional.softplus((reach-ascent-z)*1.35)/1.35
    expand=((ascent+z-1.2)*.32).sigmoid()
    rad=width*(1.+spread*expand)
    if variant=="Rigid":
        rad=width*(1.+spread*((ascent-1.2)*.32).sigmoid())
        mid=ascent+z
    s=a-c-tilt*(b+3.)-shift*z
    h=b-mid
    u=s/rad
    v=h/stretch
    cap=(-.5*(u.square()+v.square())).exp()
    core=(-.5*(s/(width*.64)).square()).exp()
    tail=core*(.5-.5*(h/1.8).tanh())
    skirt=(-.5*(((s.abs()-rad)/1.2).square()+((h+1.7)/1.25).square())).exp()
    return cap,tail,skirt,torch.sin(.38*b+.19*a),torch.cos(.38*b+.19*a)


def columns(q,site,variant):
    h=q[:,7:8]
    drift=q[:,-1:]
    s,t,u,p,r=shape(q,site,1.,variant)
    a,b,c,_,_=shape(q,site- site.new_tensor([0.,0.,1.]),1.,variant)
    d=(s-a)/h
    g=(t-b)/h
    w=(u-c)/h
    x,y,_=site.T
    # Non-advective warming, short ripples and cap/column exchange.
    one=torch.ones_like(d)
    z=drift*one
    if variant=="NoBackground":z=z*0.
    short=q[:,-2:-1]
    features=[d+.60*g,.19*g,.23*w,.12*(s+.5*t),
              z,.44*z*p,.44*z*r,short*torch.sin(.61*x+.53*y),short*torch.sin(.53*x-.61*y)]
    return torch.stack(features,1)


def init(mode,n,device,variant="Full"):
    params=draw(n,device)
    v,change=graph(mode)
    v=v.copy()
    v[:,:2]-=9.5
    site=torch.tensor(v,device=device,dtype=torch.float64)
    e=change@change.T+np.eye(len(change))*.05
    l=np.linalg.cholesky(e)
    op=torch.tensor(np.linalg.solve(l,change).T.copy(),device=device,dtype=torch.double)
    lin=torch.tensor(np.linalg.inv(l).T.copy(),device=device,dtype=torch.double)
    logs=2.*np.log(l.diagonal()).sum()
    d=len(change)
    parts=[]
    for a in params.split(1024):
        z=columns(a,site,variant)
        m=z.shape[1]
        mat=z[:,:,:d]@lin
        spec=a[:,-3:-2]
        r2=(.12*spec)**2
        identity=torch.eye(m,device=device,dtype=torch.double)
        chol=torch.linalg.cholesky(mat@mat.transpose(1,2)+r2[:,:,None]*identity)
        u=torch.linalg.solve_triangular(chol,identity.expand_as(chol),upper=False)
        gain=u@mat
        hidden=u@z[:,:,d:]
        det=2.*chol.diagonal(dim1=1,dim2=2).log().sum(1)-m*r2[:,0].log()+logs
        parts.append((gain,hidden,det))
    f,h,l=[torch.cat(g,0)for g in zip(*parts)]
    return op,f.flatten(0,1).T.contiguous(),h,l,params


def posterior(x,bank,temp=.32):
    op,F,H,ld,params=bank
    v=(x.double()-x.double()[:,:1])@op
    r=v.norm(dim=1,keepdim=True).clamp_min(1.e-22)
    m=len(params)
    y=((v/r)@F).view(len(x),m,-1)
    frac=y.square().sum(2)
    df=v.shape[-1]
    ll=-.5*(ld+df*(1.-frac).clamp_min(1.e-10).log())
    weight=(temp*ll).softmax(1)
    norm=(temp*ll).logsumexp(1,keepdim=True)-math.log(m)
    best=frac.amax(1,keepdim=True)
    coef=(weight[:,:,None]*y).flatten(1)
    p=coef@H.flatten(0,1)*r
    mean=weight@params
    variance=(weight@params.square()-mean.square()).clamp_min(0.)
    return p,torch.cat([best,norm,weight.square().sum(1,keepdim=True),mean,variance],1)
