"""H294. Weak-constraint latent dynamics on a time-parallel Fourier grid.

No per-release model switch, fitted constants, query ages or labels are inputs.
Each row is a single history and a single late packet. All branches execute
the same dense contractions. Masks remove terms after they have been formed.
"""
import numpy as np,torch
from functools import lru_cache
from . import engine197 as e
from .design80 import ctr
D=torch.float64
LABELS=("Joint","NoCurl","NoLatent","Local","Linear","Curl","Static","Companion")
# drift and diffusion in all arms. Order: elliptic, static, companion, scalar flux, reaction
SWITCH=((1,1,1,1,1),(0,1,1,1,1),(1,0,0,1,1),(0,0,0,1,1),
        (0,0,0,0,0),(1,0,0,0,0),(1,1,0,0,0),(0,0,1,1,1))
INFO=("fit","delta","edge","late","pde","penalty","age","rate","D","curl","flux","static",
      "companion","energy","norm","margin","step","objective")
T=19
AGES=tuple(range(13,19))


@lru_cache(None)
def design(dev,k):
    n=3*k+2
    i0,ix,E,A,J,r,_,Z,*_=e.geom(dev,64,k,n)
    t=lambda x:torch.as_tensor(x,dtype=D,device=dev)
    pairs=t([(i,j)for i in range(k+1)for j in range(-k,k+1)if i>0 or j>0])*(2*np.pi/64.)
    q=e.d.short.l.array(14)[0]
    target=e.d.short.l.TARGET[16:]
    def basis(x):
        phase=t(x[:,:2])@pairs.T
        return torch.cat([torch.ones_like(phase[:,:1]),phase.cos(),-phase.sin()],1)
    C=basis(q)
    Y=basis(target)
    m=len(r)
    freq=torch.cat([t([[0.,0.]]),pairs,pairs])
    lap=freq.square().sum(1)
    div=lap.clamp_min(1.e-9)
    def grad(p):
        b=(m-1)//2
        return torch.cat([Z[:1]*0,Z[b+1:],-Z[1:b+1]],0)*p[:,None]
    x,y=freq.T
    dx,dy=grad(x),grad(y)
    gate=1./(1.+(r/(.70*k*k)).square()).sqrt()
    # Products up to degree two are integrated exactly on this grid.
    base=torch.cat([Z,dx,dy,grad(y/div),grad(x/div)],1)
    zdual=(2./(n*n))*Z.T.contiguous()
    zdual[:,0]*=.5
    assert (Z@zdual-torch.eye(m,device=dev)).abs().amax()<1.e-10
    scale=(1.+r/4.).pow(1.6)
    H=torch.linalg.solve(A.T@A+torch.diag(.09*scale),A.T).T
    ixq=torch.as_tensor(q[:,2],device=dev)[None]+torch.arange(13,19,device=dev)[:,None]
    pts=torch.arange(T,device=dev,dtype=D)
    cos=((pts[:,None]+.5)*pts[None]*(np.pi/T)).cos()*np.sqrt(2./T)
    cos[:,0]/=np.sqrt(2.)
    lam=4.*(.5*np.pi/T*pts).sin().square()
    return i0,ix,E,A,C,Y,H,base,zdual,lap,gate,scale,ixq,cos,lam


def sq(a):return a.square().flatten(1).mean(1)
def dot(a,b):return (a*b).sum(1,keepdim=True)


def descend(x,fn,n):
    # Batched limited-memory BFGS with independent step lengths.
    # Exactly one trial and one gradient per row per update.
    mem=[]
    def value(x):
        with torch.enable_grad():
            u=x.detach().requires_grad_()
            obj=fn(u)
            g=torch.autograd.grad(obj.sum(),u)[0]
            return obj.detach()[:,None],g.detach()
    f,g=value(x)
    scale=torch.ones_like(f)
    passed=torch.zeros_like(f)
    for i in range(n):
        a=[]
        d=g
        for s,y,inv in reversed(mem):
            w=dot(s,d)*inv
            d=d-y*w
            a.append(w)
        d=d*scale
        for (s,y,inv),v in zip(mem,reversed(a)):d=d+s*(v-dot(y,d)*inv)
        travel=-d
        # Avoid a rejected trial changing another row's history.
        if not i:length=torch.minimum(.05/travel.abs().amax(1,keepdim=True).clamp_min(1.e-15),scale)
        step=travel*length
        val,new=value(x+step)
        ok=(val<=f+1.e-5*dot(step,g))&new.isfinite().all(1,keepdim=True)
        s=torch.where(ok,step,0.)
        y=torch.where(ok,new-g,0.)
        sy=dot(s,y)
        use=sy>1.e-21
        inv=torch.where(use,sy.clamp_min(1.e-21).reciprocal(),0.)
        scale=torch.where(use,sy/dot(y,y).clamp_min(1.e-22),scale).clamp(1.e-10,1.e4)
        mem.append((s,y,inv))
        if len(mem)>8:mem.pop(0)
        x=x+s
        g=torch.where(ok,new,g)
        f=torch.where(ok,val,f)
        length=torch.where(ok,(length*2.4).clamp_max(1.),length*.23).clamp_min(1.e-13)
        passed=passed+ok.double()
    return x,passed[:,0]/n


@torch.no_grad()
def solve(h,q,k,repeat=56,arms=tuple(range(8))):
    dev=h.device
    i0,ix,E,A,C,Y,H,B,P,L,gate,ridge,iq,O,lam=design(dev,k)
    b=len(h)
    assert h.shape==(b,4060) and q.shape==(b,75)
    assert len(arms)==len(set(arms))
    m=E.shape[1]
    ns=len(arms)
    nb=b*ns
    t=lambda z:torch.as_tensor(z,device=dev,dtype=D)
    curl,static,comp,flux,react=(t(SWITCH)[list(arms)].repeat(b,1).T[:,:,None,None]).unbind()
    expand=lambda x:x.repeat_interleave(ns,dim=0)
    a=h.double()[:,ix]
    mu=a.mean((1,2),keepdim=True)
    rms=sq(a-mu).sqrt().clamp_min(1.e-9)[:,None,None]
    a=(a-mu)/rms
    h0=expand((h.double()[:,i0]-mu[:,0])/rms[:,0])
    query=expand((q.double()-mu[:,0])/rms[:,0])
    a=expand(a)
    amp=expand(rms)
    change=a[:,1:]-a[:,:-1]
    rate=sq(change).sqrt().clamp(.002,.75)[:,None,None]
    u0=a@H
    coeff=torch.cat([u0[:,:1],u0,u0[:,-1:].expand(-1,T-11,-1)],1)
    # u and a companion at every time, one static forcing field and 11 rates.
    state=torch.cat([coeff.flatten(1),torch.zeros((nb,(T+1)*m+11),device=dev,dtype=D)],1)
    def calc(state,weight,full=False):
        u,v,f,z=state.split((T*m,T*m,m,11),1)
        u=u.view(nb,T,m)
        v=v.view(nb,T,m)
        f=f[:,None,:]
        z=z[:,None,None,:]
        logd,cx,cy,al,be,ad,s1,s2,g,au,av=z.unbind(-1)
        ed=(.65+logd).clamp(-7.,6.).exp()
        # Normalize rates by the observed history increment, per sample.
        diff=(rate*ed).clamp_max(1.75)
        w=.5*(u[:,1:]+u[:,:-1])
        w2=.5*(v[:,1:]+v[:,:-1])
        field,x,y,vy,vx=(w@B).chunk(5,-1)
        aux,ax,ay,_,_=(w2@B).chunk(5,-1)
        local=flux*(al*field*x+be*field*y)
        couple=comp*(.8*aux*y+au*aux)
        scalar=react*(s1*field+.3*s2*(field.square()-1.))
        nonlocal_term=curl*ad*(x*vy-y*vx)
        rr=scalar+nonlocal_term-cx*x-cy*y-local-couple
        latent=comp*(av*field+.3*g*aux-al*field*ax-.8*aux*ay)
        pu=u[:,1:]-u[:,:-1]+diff*w*L-rate*(rr@P+static*f)
        pv=v[:,1:]-v[:,:-1]+diff*w2*L-rate*(latent@P)
        err=u[:,1:11]@A.T-a
        error=sq(err)+.09*sq(u[:,0]@E.T-h0)
        delta=sq(err[:,1:]-err[:,:-1])
        allq=u@C.T
        picked=allq[:,iq,torch.arange(C.shape[0],device=dev)]
        costs=(picked-query[:,None]).square().mean(-1)
        hard,age=costs.min(1)
        late=costs.mean(1) if weight<.08 else hard
        pde=m*(sq(pu)+.6*sq(pv))
        prior=(.00008*m*sq(u*ridge.sqrt())+.0008*m*sq(v*ridge.sqrt())+
               .0012*m*sq(f*ridge.sqrt())+.00012*z.square().sum((1,2,3)))
        obj=error+.18*late+.3*delta+weight*pde+prior
        if not full:return obj
        margin=costs.sort(1).values[:,:2].diff(dim=1)[:,0]
        tau=age+13
        jj=torch.arange(nb,device=dev)
        slope=u[jj,tau]-u[jj,tau-1]
        extrap=ctr(slope@Y.T)
        law=ctr((slope-pu[jj,tau-1])@Y.T)
        out=torch.stack([extrap,law],1)*amp
        info=torch.stack([error.sqrt(),delta.sqrt(),sq(err[:,-1]).sqrt(),hard.sqrt(),pde.sqrt(),
            prior,tau,rate[:,0,0],diff[:,0,0],(ad*rate*curl)[:,0,0],(al*rate*flux)[:,0,0],
            (sq(f).sqrt()*static[:,0,0]),(sq(v).sqrt()*comp[:,0,0]),sq(u).sqrt(),sq(extrap).sqrt(),
            margin,success,obj],1)
        return out.view(b,ns,2,16),info.view(b,ns,-1)
    for weight in (.04,.8,18.,360.):
        # Change of variables for time coupling, redone at every penalty.
        W=O/(1.+(weight*lam)[None,:]).sqrt()
        def unwhiten(tick):
            u,s=tick.split((2*T*m,m+11),1)
            w=(W@u.reshape(nb*2,T,m))*gate
            return torch.cat([w.view(nb,-1),s[:,:m]*.65*gate,s[:,m:]*3.],1)
        fn=lambda t:calc(state+unwhiten(t),weight)
        step,success=descend(torch.zeros_like(state),fn,repeat)
        state=state+unwhiten(step)
    out,info=calc(state,weight,True)
    assert out.isfinite().all() and info.isfinite().all()
    return out,info
