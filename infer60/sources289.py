"""H289. Infer compact excitation measures jointly with propagation.

This is an explicit low-complexity initial-condition prior. All physical
branches receive it for the narrow comparison. No metadata, trajectory
index, seed, true equation parameter or truth field is read by the fit.
"""
import torch,numpy as np
from functools import lru_cache
from . import green287 as g
from .design80 import ctr,rms
D=torch.double
EPS=1.e-14


@lru_cache(None)
def eig(dev,edge):
    v,V,W=g.axis(edge)
    asd=lambda x:torch.as_tensor(x,device=dev,dtype=D)
    return asd(v[:,None]+v[None]),asd(V),asd(W)


def grid(dev):
    return torch.arange(64.,dtype=D,device=dev)


def project(s,V,W):
    return V@s@W.T


def evol(rate,decay,f,time,derivative=False):
    val,dc,dg=g.temporal(rate,decay,f.flatten(),time)
    v=lambda t:t.unflatten(-1,(64,64))
    return (v(val),v(dc),v(dg))if derivative else v(val)


def opening(h,edge,rate,decay):
    # Adjoint migration. Score spatial support with normalized energy.
    ids,lo,hi,xy,late,core,clock=g.coords(h.device)
    f,V,W=eig(h.device,edge)
    T=evol(rate,decay,f,torch.arange(1.,11.,device=h.device,dtype=D))
    field=h.new_zeros((len(h),10,64,64))
    field[:,:,xy[:,0],xy[:,1]]=h
    co=project(field,V.T,V.T)
    return project((T*co).sum(1),W.T,W.T)


def compute(p):
    # One row holds speed, damping, then K copies of x,y,width,gain.
    n=len(p)
    z=p[:,2:].unflatten(1,(-1,4))
    a,b,s,t=z.unbind(2)
    xy=grid(p.device)
    dx=xy[:,None]-a[:,:,None,None]
    dy=xy[None,:]-b[:,:,None,None]
    inv=s[...,None,None].square().reciprocal()
    u=(dx.square()+dy.square())*inv
    y=(-.5*u).exp()
    signal=y*t[...,None,None]
    grad=torch.stack((signal*dx*inv,signal*dy*inv,signal*u/s[...,None,None],y),2)
    return signal.sum(1),grad.flatten(1,2)


def normalize(p):
    z=p[:,2:].unflatten(1,(-1,4))
    bounds=p.new_tensor([[0.,63.],[0.,63.],[.95,11.],[.02,2.5]])
    q=torch.maximum(torch.minimum(z,bounds[:,1]),bounds[:,0])
    return torch.cat((p[:,0:1].clamp(.12,9.),p[:,1:2].clamp(0.,.15),q.flatten(1)),1)


def render(p,edge,time,stations,with_jac=False):
    frame,dS=compute(p)
    f,V,W=eig(p.device,edge)
    step=evol(p[:,0],p[:,1],f,time,with_jac)
    x,y=stations.T
    co=project(frame,W,W)[:,None]
    def extract(c):
        return project(c,V,V)[...,x,y]
    if not with_jac:return extract(co*step)
    T,C,G=step
    obs=extract(co*T)
    rate=extract(co*C)
    decay=extract(co*G)
    param=extract(project(dS,W,W)[:,:,None]*T[:,None])
    J=torch.cat((rate[:,None],decay[:,None],param),1)
    return obs,J


def optimize(p,edge,time,sites,y,steps=8,mode="joint"):
    n=len(p)
    q=p.clone()
    damp=p.new_full((n,),.005)
    cost=p.new_full((n,),1.e40)
    best=p.clone()
    eye=torch.eye(p.size(1),device=p.device,dtype=D)
    limit=p.new_tensor([.25,.01]+[1.8,1.8,1.4,.4]*((p.size(1)-2)//4))
    for it in range(steps+1):
        pred,J=render(q,edge,time,sites,True)
        J=J.flatten(2)
        residual=(y-pred).flatten(1)
        obj=residual.square().sum(1)
        update=obj<cost
        best=torch.where(update[:,None],q,best)
        cost=torch.minimum(obj,cost)
        if it==steps:break
        damp=torch.where(update,damp*.4,damp*4.).clamp(.000001,4.)
        if mode=="static":J[:,:2]=0.
        if mode=="unit":J[:,5::4]=0.
        if mode=="nodamp":J[:,1]=0.
        mass=J.square().sum(2).clamp_min(1.e-9).sqrt()
        normal=J/mass[:,:,None]
        H=normal@normal.mT
        R=normal@residual.unsqueeze(2)
        move=torch.linalg.solve(H+damp[:,None,None]*eye,R).squeeze(2)/mass
        scale=(move.abs()/limit).amax(1).clamp_min(1.)
        trial=normalize(q+move/scale[:,None])
        q=torch.where(update[:,None],trial,.35*q+.65*best)
    return best,cost


def propose(p,res,edge,steps,starts=3):
    """Locate one extra atom using the adjoint and fit under normalization."""
    ids,lo,hi,xy,late,core,clock=g.coords(p.device)
    n=len(p)
    image=opening(res,edge,p[:,0],p[:,1])
    # Avoid an edge-scale bias. Under a spatial trace prior the adjoint
    # contains contributions from the nonorthogonal constant solutions.
    z=grid(p.device)
    dist=(z[:,None]-z[None])**2
    widths=p.new_tensor([1.75,3.,4.5,6.1,8.])
    B=(-dist/(2.*widths[:,None,None].square())).exp()
    B=B/B.square().sum(-1,True).sqrt()
    corr=B@image[:,None]@B.mT
    for j in range(2,p.size(1),4):
        dx=(p[:,j,None,None]-z[:,None]).square()
        dy=(p[:,j+1,None,None]-z[None]).square()
        corr=corr*(1.-.82*(-.5*(dx+dy)/(p[:,j+2,None,None].square()+EPS)).exp())[:,None]
    choices=[]
    radius=(z[:,None]-z[None])**2
    for j in range(starts):
        key=corr.flatten(1).argmax(1)
        l,m=(key%4096)//64,key%64
        choices.append(torch.stack((l,m,widths[key//4096],p.new_ones(n)),1))
        far=(radius[l,:,None]+radius[m,None,:])>36.
        corr=corr.masked_fill(~far[:,None],-1.e25)
    atom=torch.stack(choices,1)
    t=torch.arange(1.,11.,device=p.device,dtype=D)
    first=torch.cat((p[:,None,:2].expand(-1,starts,-1),atom),2).flatten(0,1)
    # Optimize each start against the unexplained component.
    actual=res.repeat_interleave(starts,0)
    x,cost=optimize(first,edge,t,xy,actual,steps,mode="static")
    pick=cost.reshape(n,starts).argmin(1)
    return torch.cat((p,x.reshape(n,starts,-1)[torch.arange(n,device=p.device),pick,2:]),1)


def full(h,theta,edge,kind="joint",order=4):
    ids,lo,hi,xy,late,core,clock=g.coords(h.device)
    hist=h[:,ids].double()
    time=torch.arange(1.,11.,device=h.device,dtype=D)
    state=theta.clone()
    res=hist
    models=[]
    for r in range(order):
        seed=propose(state,res,edge,4)
        state,cost=optimize(seed,edge,time,xy,hist,7,kind)
        res=hist-render(state,edge,time,xy)
        models.append((state,cost))
    return models


def lifting(p,edge,q):
    ids,lo,hi,xy,late,core,clock=g.coords(p.device)
    C=torch.cat((late,core),0)
    time=torch.arange(10.,19.,device=p.device,dtype=D)
    estimate=render(p,edge,time,C)
    pred=ctr(estimate[:,:,75:].diff(dim=1))[:,1:]
    tc=torch.arange(12,19,device=p.device)
    Q=estimate[:,(tc[:,None]+clock[None]-10),torch.arange(75,device=p.device)]
    residual=q[:,:,None]-Q[:,None]
    norm=q.square().mean(2).sqrt().clamp_min(1.e-7)
    delta=q[...,hi]-q[...,lo]
    den=delta.square().mean(-1).sqrt().clamp_min(1.e-7)
    score=.55*rms(residual)/norm[:,:,None]+.45*rms(residual[...,hi]-residual[...,lo])/den[:,:,None]
    i=torch.arange(len(q),device=p.device)[:,None]
    j=torch.arange(q.size(1),device=p.device)[None]
    step=score.argmin(2)
    best=score[i,j,step]
    jump=score.sort(2).values[:,:,1]-best
    return pred[i,step],best,12.+step,jump


def select(h,q,theta,edge,order=4):
    ids,lo,hi,xy,late,core,clock=g.coords(h.device)
    norm=h[:,ids].double().square().sum((1,2)).clamp_min(1.e-14)
    q=q.double()
    models=full(h,theta,edge,order=order)
    out=[]
    scores=[]
    extras=[]
    for j,(p,cost)in enumerate(models):
        y,loss,age,gap=lifting(p,edge,q)
        hist=(cost/norm).sqrt()[:,None].expand_as(loss)
        gain=lambda v:v[:,None].expand_as(loss)
        data=torch.stack((hist,loss,age,gap,gain(p[:,0]),gain(p[:,1]),loss*0.+j+1,loss*0.+g.EDGES.index(edge)),2)
        price=hist+loss+.00001*(j+1)
        out.append(y)
        scores.append(price)
        extras.append(data)
    P=torch.stack(scores,2)
    return torch.stack(out,2),torch.stack(extras,2),P


def softpick(y,z,price):
    b=torch.arange(len(y),device=y.device)[:,None]
    m=torch.arange(y.size(1),device=y.device)[None]
    best=price.argmin(2)
    return y[b,m,best],z[b,m,best]


NAMES=("Resolve","Admit","Matched","Consensus","Simple","One","Two","Three","Four","Trace","Fixed","Wrap","Mirror","Uniform")
FIELDS=("history","packet","age","margin","rate","decay","order","edge")


def run(h,q,params):
    cases=[select(h,q,params[:,j],edge)for j,edge in enumerate(g.EDGES)]
    y,Z,c=[torch.cat(a,2)for a in zip(*cases)]
    a,info=softpick(y,Z,c)
    direction=softpick(y,Z,Z[...,0])[0]
    prob=(-(c+.00001).log()*3.).softmax(2)
    mean=(prob[...,None]*y).sum(2)
    hold=softpick(y,Z,Z[...,1])[0]
    gain=1./(1.+(c.amin(2)/.22).pow(2.))
    at=lambda sl:softpick(y[:,:,sl],Z[:,:,sl],c[:,:,sl])[0]
    stack=[a,a*gain[...,None],hold,mean,direction,
          *[at(slice(j,None,4))for j in range(4)],
          *[at(slice(4*j,4*j+4))for j in range(4)],y.mean(2)]
    return torch.stack(stack,2),info,y,Z


def speed(h):
    ids=g.coords(h.device)[0]
    hist=h[:,ids].double()
    hist=hist/rms(hist.flatten(1))[:,None,None].clamp_min(1.e-8)
    return torch.stack([g.profile(hist,kind,24,.002)[0]for kind in g.EDGES],1)
