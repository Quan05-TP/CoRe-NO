"""H280. Unknown dispersion recovered by projected response sensitivities.

No case labels, geometry hints, shared seed or access to another query.
Fit the history. Use late data to resolve the clock and support, then
condition the spatial state on the residual in the same sensor packet.
"""
import torch,numpy as np
from . import phase260 as ph
from .design80 import rms,ctr
D=torch.double
EPS=1.e-13
# Polynomial in squared spatial frequency, including a free intercept.
FORMS=((1,),(0,1),(2,),(0,1,2))
CONFIG=((4,False),(6,False),(6,True),(8,True),(10,True))
NAMES=("Projected","Raw","History","Capped","Evidence","Unidentified","Consensus","NoClock","Bare",
       "Acoustic","Mass","Plate","Composite","Low","Medium","Velocity","Upper","Wide","Joint")
FIELDS=("cost","clock","residual","lag","avalue","bvalue","cvalue","k","free","basis",
        "width","spread","confidence","disagreement","velocity","leak","forward","guard","rel")


def columns(freq,ix):
    return torch.stack([freq.pow(2*j)for j in ix],1)


def init(v,left,U):
    # 2*(1-cos(w)) fitted from the three-term recurrence. The inverse
    # is only used to start the variable projection, never to invert
    # an entire field in the absence of a temporal constraint.
    z=v@left.T
    mid=z[:,1:-1]
    d=2.*mid-z[:,2:]-z[:,:-2]
    l2=mid.square().sum(1)
    b=(d*mid).sum(1)
    eps=(l2.mean(1,True)*.003+EPS)
    y=(1.-.5*b/(l2+eps)).clamp(-.98,1.).acos().square()
    w=l2/(l2+.12*l2.mean(1,True)+EPS)
    cov=U.T@(U*w[:,:,None])
    r=U.T@(w*y)[:,:,None]
    return torch.linalg.solve(cov+torch.eye(len(U.T),device=v.device,dtype=D)*.000001,r).squeeze(2)


def profile(v,geo,ix,free):
    ids,lo,hi,X,B,C,freq,costs,t,future,clock,speeds,left=geo
    F=columns(freq,ix)
    M=F.size(1)
    dim=F.amax(0)
    U=F/dim
    ceiling=v.new_tensor([(.96,12.,19.)[j]for j in ix])*dim
    def project(z):
        return torch.minimum(z.clamp_min(1.e-7),ceiling)
    def root(z):return (z@U.T).clamp_min(1.e-11).sqrt()
    def expand(a):return torch.cat((a,a),-1)if free else a
    S=expand(X)
    gram=S.T@S
    rhs=v@S
    cost=expand(costs).square()*(.0001 if free else .000025)
    prior=torch.diag(cost)
    def evaluate(z):
        omega=root(z)
        angle=omega[:,None]*t[:,None]
        T=torch.cat([angle.cos(),angle.sin()],2)if free else angle.cos()
        L=torch.linalg.cholesky(gram*(T.mT@T)+prior)
        a=torch.cholesky_solve((rhs*T).sum(1)[:,:,None],L).squeeze(2)
        residual=v-(a[:,None]*T)@S.T
        value=residual.square().sum((1,2))+(a.square()*cost).sum(1)
        return value,a,L,residual,T,angle,omega
    guess=project(init(v,left,U))
    typical=rms(v.diff(dim=1).flatten(1)).square().clamp(.0004,5.)
    default=typical[:,None]*v.new_tensor([{0:.23,1:1.4,2:1.8}[j]for j in ix])
    score=v.new_full((len(v),),1.e25)
    keep=guess
    def choose(z,loss):
        nonlocal keep,score
        keep=torch.where((loss<score)[:,None],z,keep)
        score=torch.minimum(loss,score)
    for s in (guess,guess*.65,guess*1.45,default,.4*default,default*1.95):
        s=project(s)
        choose(s,evaluate(s)[0])
    z=keep
    eye=torch.eye(M,dtype=D,device=v.device)
    for it in range(9):
        obj,a,L,r,T,theta,w=evaluate(z)
        choose(z,obj)
        trig=torch.cat((-theta.sin(),theta.cos()),2)if free else -theta.sin()
        D0=(trig*a[:,None])*t[:,None]/(2.*expand(w)[:,None])
        directions=expand(U.T)
        J=((D0[:,None]*directions[None,:,None])@S.T)
        K=(T[:,None]*(J@S)).sum(2).transpose(1,2)
        inverse=torch.cholesky_solve(K.contiguous(),L)
        J=J.flatten(2)
        # Exact gradient and positive semidefinite projected Gauss-Newton
        # matrix. Eliminate nuisance initial amplitudes before the step.
        gram0=J@J.transpose(1,2)-K.transpose(1,2)@inverse
        target=(J@r.flatten(1).unsqueeze(2))
        damp=.000001+.00001*gram0.diagonal(dim1=1,dim2=2).mean(1).clamp_min(0.)
        move=torch.linalg.solve(gram0+damp[:,None,None]*eye,target).squeeze(2)
        # Active-face correction when a polynomial coefficient is zero.
        if M>1:
            proposed=z+move
            boundary=(proposed<0.)|(proposed>ceiling)
            clip=(project(proposed)-z)*boundary
            interior=(~boundary).to(D)
            reduced=gram0*interior[:,:,None]*interior[:,None,:]
            g=(target.squeeze(2)-(gram0@clip.unsqueeze(2)).squeeze(2))*interior
            move=clip+torch.linalg.solve(reduced+damp[:,None,None]*eye,g.unsqueeze(2)).squeeze(2)
        f=.8 if it<3 else .98
        step=(.06+.85*z).clamp_max(.8)
        z=project(z+f*torch.minimum(torch.maximum(move,-step),step))
    choose(z,evaluate(z)[0])
    value,a,L,r,T,_,w=evaluate(keep)
    param=v.new_zeros((len(v),3))
    param[:,list(ix)]=keep/dim
    return w,a,L,r,param.sqrt()


def query(h,q,k,free):
    geo=ph.setup(h.device,64,k,.006,free)
    ids,lo,hi,X,B,C,freq,costs,t,future,clock,speeds,left=geo
    v=ctr(h[:,ids].double())
    unit=rms(v.flatten(1)).clamp_min(1.e-9)
    v=v/unit[:,None,None]
    change=rms(v.diff(dim=1).flatten(1)).clamp_min(.000001)
    late=q[...,lo].double()
    diff=q[...,hi].double()-late
    prev=late[:,:,:9]-q[...,:9].double()
    dev=ph.w.fault(diff)
    def value(ix):
        w,a,L,r,param=profile(v,geo,ix,free)
        dust=rms(r.flatten(1))
        velo=rms(r.diff(dim=1).flatten(1))/change
        def A(X,t):
            theta=w[:,None,None,:]*t[...,None]
            return torch.cat((theta.cos(),theta.sin()),-1)*torch.cat((X,X),1)if free else theta.cos()*X
        B0=C-C.mean(0,True)
        O=A(B,future[:,None]+clock[None])
        R=A(B0,future[:,None])-A(B0,future[:,None]-1.)
        H=(O@a[:,None,:,None])[...,0]*unit[:,None,None]
        ll=ctr(late[:,:,None]-H[:,None,:,lo])
        dd=ctr(diff[:,:,None]-(H[:,None,:,hi]-H[:,None,:,lo]))
        bb=ctr(prev[:,:,None]-(H[:,None,:,lo[:9]]-H[:,None,:,:9]))
        e=rms(ll)/ph.w.fault(late)[:,:,None]
        ed=rms(dd)/dev[:,:,None]
        eb=rms(bb)/ph.w.fault(prev)[:,:,None]
        score=.45*e+.45*ed+.1*eb
        sel=score.argmin(2)
        b=torch.arange(len(h),device=h.device)[:,None]
        n=torch.arange(q.size(1),device=h.device)[None]
        reduce=lambda x:x[b,n,sel]
        J=O[b,sel]
        G=R[b,sel]
        raw=(G@a[:,None,:,None])[...,0]*unit[:,None,None]
        natural=(R[:,2]@a[:,:,None])[...,0]*unit[:,None]
        packet=torch.cat((reduce(ll),reduce(dd),reduce(bb)),2)
        Z=torch.cat([F-F.mean(2,True)for F in (J[:,:,lo],J[:,:,hi]-J[:,:,lo],J[:,:,lo[:9]]-J[:,:,:9])],2)
        inv=torch.cholesky_solve(Z.mT,L[:,None])
        cross=G@inv
        area=Z@inv
        eye=torch.eye(75,device=h.device,dtype=D)
        def update(weight):
            coef=torch.linalg.solve(area+eye*weight,packet[...,None])
            return raw+(cross@coef)[...,0]
        adjusted=update(1.)
        exact=update(.0003)
        penalty=(.5*(dust+velo))[:,None]+reduce(score)
        width=score.sort(2).values
        gap=width[...,1]-width[...,0]
        scale=lambda x:x[:,None].expand_as(dev)
        ratio=rms(adjusted)/dev
        conf=1./(1.+(penalty/.24).square())
        info=torch.stack([penalty,sel+11.,scale(dust),reduce(score),*[scale(x)for x in param.T],
            0.*dev+k,0.*dev+float(free),0.*dev+FORMS.index(ix),gap,ratio,conf,rms(raw-exact)/dev,scale(velo),
            torch.linalg.vector_norm(cross,dim=(2,3)),reduce(ed),reduce(e),reduce(eb)],-1)
        return torch.stack((adjusted,raw,exact,natural[:,None].expand_as(raw)),2),info
    return [value(ix)for ix in FORMS]


def block(h,q):
    cases=[item for k,free in CONFIG for item in query(h,q,k,free)]
    y,I=[torch.stack(v,2)for v in zip(*cases)]
    price=I[...,0]
    order=price.argmin(2)
    i=torch.arange(len(h),device=h.device)[:,None]
    j=torch.arange(q.size(1),device=h.device)[None]
    info=I[i,j,order]
    a,x,f,b=y[i,j,order].unbind(2)
    late=ph.setup(h.device,64,4,.006,False)[1:3]
    spread=ph.w.fault(q[...,late[1]].double()-q[...,late[0]].double())
    norm=lambda v:v*(2.5*spread/rms(v).clamp_min(1.e-12)).clamp_max(1.)[...,None]
    W=(-(price+.00005).log()*5.).softmax(2)
    g=info[...,12:13]
    mix=(W[...,None]*y[:,:,:,0]).sum(2)
    chosen=lambda s:y[:,:,s,0][i,j,price[:,:,s].argmin(2)]
    simple=chosen(slice(0,None,len(FORMS)))
    specialized=[chosen(slice(r,None,len(FORMS)))for r in range(len(FORMS))]
    bandwidth=[chosen(slice(r*len(FORMS),(r+1)*len(FORMS)))for r in range(len(CONFIG))]
    values=[a,f,x,norm(a),norm(a)*g,simple*g,mix,b,f*g,*specialized,*bandwidth,.65*a+.35*f]
    assert len(values)==len(NAMES)
    return torch.stack(values,2),info


def solve(h,q):
    def fixed(x,y):
        num=len(x)
        idx=torch.arange(16,device=x.device).clamp_max(num-1)
        return tuple(v[:num]for v in block(x[idx],y[idx]))
    return tuple(torch.cat(v)for v in zip(*[fixed(x,y)for x,y in zip(h.split(16),q.split(16))]))
