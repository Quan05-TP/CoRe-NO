"""Profile a second, slowly varying component using exterior levels only.

Absolute offsets are free. The extra unknown scales the same spreading
law as the fast component. Use the same initial exterior fit, then
solve the two-variable separable inverse with bounded background gain.
A null broad response is a nested model. No case identifier appears.
"""
import torch
from . import rays
from frontier36 import risk


def fields(h,q,derivatives=False,decay=.004):
    x,y,t=q.T
    u,v,d,r,c=h.unsqueeze(-1).unbind(-2)
    rho=x*x+y*y
    z=rho*r-2.*(x*u+y*v)
    norm=(1.+z*r).clamp_min(.0001).sqrt()
    delay=z/(norm+1.)
    f=c*t-d-delay
    wide=-torch.exp(-decay*f.abs())
    def jac(signal,g):
        a=signal/norm
        b=g/norm
        dd=(b+a*r/norm)/norm
        partial=-.5*dd*(rho-delay.square())-a*delay/norm
        return a,torch.stack([dd*x,dd*y,-b,partial],-2)
    if not derivatives:return rays.screen(f)/norm,wide/norm
    k,s=rays.screen(f,True)
    a,g=jac(k,s)
    b,h=jac(wide,-decay*f.sign()*wide)
    return a,b,g,h


def center(z):
    return z-z.mean(-1,True)


def project(y,h,q,prior=0.,ridge=1.e-7,spread=.0,diff=False,bounds=(0.,.044)):
    f=fields(h,q,diff)
    x,w=map(center,f[:2])
    dot=lambda a,b:(a*b).sum(-1)
    yy=y[:,None]
    # Minimize ||y-Ax-Bw||^2 + ridge A^2 + spread (B-prior A)^2,
    # bounding B/A. Include the endpoints and zero amplitude as choices.
    xx=dot(x,x)+ridge+spread*prior**2
    ww=dot(w,w)+spread
    xw=dot(x,w)-spread*prior
    xy=dot(yy,x)
    wy=dot(yy,w)
    a=xy*ww-wy*xw
    b=wy*xx-xy*xw
    c=(b/a.clamp_min(1.e-30)).clamp(*bounds)
    c=torch.stack((torch.where(a>1.e-24,c,torch.full_like(c,prior)),
                   torch.full_like(c,bounds[0]),torch.full_like(c,bounds[1])),-1)
    z=xy[...,None]+c*wy[...,None]
    den=(xx[...,None]+c*(2.*xw[...,None]+c*ww[...,None])).clamp_min(1.e-18)
    alpha=z.clamp_min(0.)/den
    val=z*alpha
    power,index=val.max(2,True)
    level=c.gather(-1,index)
    alpha=alpha.gather(-1,index)
    if not diff:return power[...,0],alpha,level
    g=center(f[2]+level[...,None]*f[3])
    return power[...,0],alpha,level,x,w,g


def refine(y,h,q,steps=8,**kw):
    q0=q[:75]
    baseline=h[...,2:3].round()
    unit=q.new_tensor([.068,.068,.26,.007])
    eye=torch.eye(6,dtype=q.dtype,device=q.device)
    for j in range(steps):
        s,a,b,x,w,g=project(y,h,q0,diff=True,**kw)
        residual=y[:,None]-a*(x+b*w)
        jac=torch.cat([g*(a[...,None]*unit[:,None]),x[...,None,:],w[...,None,:]],-2)
        M=jac@jac.transpose(-2,-1)
        right=jac@residual[...,None]
        L,info=torch.linalg.cholesky_ex(M+(.004 if j<2 else .00012)*eye)
        v=torch.cholesky_solve(right,L).squeeze(-1)[...,:4]
        v=v*(1.25/v.norm(dim=-1,keepdim=True).clamp_min(1.e-9)).clamp_max(1.)
        u=h.clone()
        u[...,:4]+=v*unit
        uv=u[...,:2]
        uv.div_(uv.norm(dim=-1,keepdim=True).clamp_min(1.000001))
        u[...,2:3]=baseline+(u[...,2:3]-baseline).clamp(-.51,.51)
        u[...,3].clamp_(.00043,.15)
        t=project(y,u,q0,**kw)[0]
        h=torch.where(((info==0)&(t>=s))[...,None],u,h)
    power,a,b=project(y,h,q0,**kw)
    v,w=fields(h,q[75:])
    response=a*(v+b*w)
    return response[...,:16]-response[...,16:],power/75.,a,b,h


def predict(x,first,other,batch=256,**kwargs):
    q,_=rays.geom(x.device)
    blocks=[]
    for t,s,u in zip(x.split(batch),first.split(batch),other.split(batch)):
        z=center(t.double())
        r=risk.rms(z)
        starts=torch.stack([s[:,9:14],u[:,9:14]],1)
        alt=starts.clone()
        alt[...,4]=8.-alt[...,4]
        f=torch.cat((starts,alt),1)
        p,score,a,b,h=refine(z/r,f,q,**kwargs)
        i=score.argmax(1)
        take=lambda g:g[torch.arange(len(t),device=x.device),i]
        y=take(p)
        m=risk.rms(y)
        t=take(score)[:,None]
        stats=torch.cat((t,m,take(a),take(b),take(h)),1)
        blocks.append((y*r,stats))
    return tuple(torch.cat(v) for v in zip(*blocks))
