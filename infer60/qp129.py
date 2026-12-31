"""Which corrections have positive conditional value on an unfamiliar packet?

The learned quantities are two conditional moments. Given lower bounds
on the moments, solve the minimax action for squared loss, per band.
A separate decision remains when the assumed bounds fail after transfer.
"""
import torch
from torch import nn
from . import convert128 as a
from .design80 import ctr,rms

ARMS=("Envelope","Narrow","Wide","Point","NoBias","NoLoss","One","Flat",
      "NoState","NoReader","Neutral","Fixed","Diag","OmitLaw","OmitRead","OmitBoth")
OPTIONS=("Primary","OnlyPrior","GateOff","NoState","NoReader","Reverse",
         "State","Adapter","Fixed","Point","Diag","Wide","Half","Scale",
         "Invert","Aggressive","Zero")
INFO=("a","b","positive","predicted","l2","sign","reader_moment","confidence","radius",
      "gain","support","drift","rad_state","rad_reader")
EPS=1.e-8


def pack(f,e,band,x,checks):
    space,state,reader,h,b=a.pack(f,e,band,x,checks)
    trust=x[:,1]
    held=x[:,6]
    # Low overlap makes exterior ranking unreliable when all estimators
    # struggle. Avoid tuning the gain on almost exactly recovered fields.
    far=a.rate(x[:,0],.32,.95)
    supported=a.rate(held,.73,.94)*a.rate(.15-x[:,32],.05,.38)
    unrelated=a.rate(held,.44,.75)*a.rate(.50-trust,.05,.36)
    k=a.rate(trust,.44,.77)*supported
    start=a.blend(space,.5*(f[:,:,2]+f[:,:,6]),(k*far)[:,None])
    anchor=f[:,:,0]*(1.-.85*h[:,-1,None,None])
    start=a.blend(start,anchor,(far*unrelated)[:,None])
    c=a.rate(held,.19,.68)*(.32+.68*(1.-k*far))
    # Movement allowed when the fitted law has independent support.
    protect=torch.maximum(c,h[:,-3])
    b=torch.cat((a.contrast(start,state),a.contrast(start,reader),b[:,:,8:]),2)
    return start,state,reader,torch.cat((h,protect[:,None]),1),b


def optimal(s,t,u,v,w,amax,bmax):
    """Solve the rectangular quadratic exactly via edges and interior.

    Coefficients u,v,w are the two diagonal entries and cross term of
    the (possibly regularized) Gram matrix. s,t are lower moments.
    """
    def box(z,m):return torch.minimum(z.clamp_min(0.),m)
    det=(u*v-w*w).clamp_min(1.e-25)
    p=box((s*v-t*w)/det,amax)
    q=box((t*u-s*w)/det,bmax)
    x=s*0.
    y=t*0.
    A=torch.stack((x,x,amax,box(s/u,amax),box((s-bmax*w)/u,amax),p),-1)
    B=torch.stack((y,box(t/v,bmax),box((t-amax*w)/v,bmax),y,bmax,q),-1)
    delta=A*(2.*s[...,None]-u[...,None]*A-2.*w[...,None]*B)+B*(2.*t[...,None]-v[...,None]*B)
    j=delta.detach().argmax(-1,True)
    def take(z):return z.gather(-1,j).squeeze(-1)
    return take(A),take(B),take(delta)


class Policy(nn.Module):
    def __init__(self,opt="Envelope"):
        super().__init__()
        self.opt=opt
        assert opt in ARMS
        self.trunk=a.layer(63,48,32)
        self.band=a.layer(36,48,32)
        self.head=a.layer(64,48,5)
        self.register_buffer("modes",torch.eye(3))

    def forward(self,parts,report=False):
        base,state,reader,h,b=parts
        prior,radius,valid,drift,zero,allow=h[:,-6:].unbind(-1)
        n=len(h)
        emb=self.trunk(h)
        ctx=self.band(torch.cat((b,self.modes.expand(n,3,3)),2))
        z=self.head(torch.cat((emb[:,None].expand(-1,3,32),ctx),2))
        if self.opt=="Flat":z=z.mean(1,True).expand_as(z)
        adj,loc,change,state_r,reader_r=z.unbind(-1)
        # Conditional projected moments per squared movement.
        r=radius[:,None]
        d=drift[:,None]
        p=prior[:,None]
        k=valid[:,None]
        f=allow[:,None]
        gain=1.+.18*adj.tanh()*f
        if self.opt=="One":gain=gain*0.+1.
        stem=base*gain[...,None]
        state0=state-stem
        reader0=reader-stem
        noise=.002*(a.energy(stem)+a.energy(base))+.00001
        u=a.energy(state0)+noise
        v=a.energy(reader0)+noise
        w=a.inner(state0,reader0)
        if self.opt=="NoBias":p=.5+p*0.
        if self.opt=="Neutral":
            p=.5+p*0.
            k=k*0.+1.
        m1=p+.57*loc.tanh()
        m2=.08+.48*change.tanh()
        # These scales describe residual dispersion. They are not confidence levels.
        r1=(.028+.19*r)*(.5+state_r.sigmoid())
        r2=(.05+.16*d)*(.5+reader_r.sigmoid())
        factor={"Point":0.,"Wide":2.,"Narrow":.4}.get(self.opt,1.)
        aa=k.expand_as(m1)
        bb=(f*(.48-.24*d)).expand_as(m1)
        if self.opt in ("NoState","OmitLaw","OmitBoth"):aa=aa*0.
        if self.opt in ("NoReader","OmitRead","OmitBoth"):bb=bb*0.
        if self.opt=="Diag":w=w*0.
        if self.opt=="Fixed":
            m1=p.expand_as(m1)
            aa=aa*0.+1.
            bb=bb*0.
            factor=0.
        s=(m1-r1*factor)*u
        t=(m2-r2*factor)*v
        x,y,margin=optimal(s,t,u,v,w,aa,bb)
        q=stem+x[...,None]*state0+y[...,None]*reader0
        pred=ctr(q.sum(1))
        if not report:return pred
        return pred,(stem,state0,reader0,x,y,m1,m2,r1,r2,u,v,w,aa,bb,margin,gain)


def loss(model,row):
    *parts,y,scale=row
    pred,view=model(parts,True)
    stem,D,R,x,b,m1,m2,r1,r2,u,v,w,aa,bb,margin,gain=view
    main=torch.linalg.vector_norm(pred*scale[:,None]-y,dim=-1)/4.
    gap=y[:,None]-stem.detach()*scale[:,None,None]
    def residual(move,coef,den,r):
        p=a.inner(move.detach(),gap)*scale[:,None]
        energy=den.detach()*scale.square()[:,None]
        weight=(energy/(.003+energy)).detach()
        target=(p/(energy+.00001)).detach().clamp(-1.5,1.5)
        delta=target-coef
        return weight*(delta.square()+.65*(delta.detach().abs().clamp(0.,.55)-r).square())
    aux=residual(D,m1,u,r1)+residual(R,m2,v,r2)
    reg=.002*(gain-1.).square()
    if model.opt=="NoLoss":aux=aux*0.
    return (main+(.075*aux+reg).mean(1)).mean()


def variants(model,parts):
    y,z=model(parts,True)
    stem,D,R,x,b,m1,m2,r1,r2,u,v,w,aa,bb,margin,gain=z
    base,state,reader,h,_=parts
    def choose(t,l):return ctr((stem+t[...,None]*D+l[...,None]*R).sum(1))
    def update(k=1.,diag=False,remove=""):
        alpha,beta,_=optimal((m1-k*r1)*u,(m2-k*r2)*v,u,v,w*0. if diag else w,
              aa*0. if remove=="state" else aa,bb*0. if remove=="reader" else bb)
        return choose(alpha,beta)
    def total(t):return ctr(t.sum(1))
    prior=h[:,-6:-5]
    pred=torch.stack((y,total(base),total(stem),update(remove="state"),
           update(remove="reader"),choose(-x,b),total(state),total(reader),
           choose(prior,b*0.),update(0.),update(diag=True),update(2.),choose(.5*x,.5*b),
           choose(1.12*x,1.12*b),choose(1.-prior,b*0.),update(-1.),y*0.),1)
    report=torch.stack((x.mean(1),b.mean(1),((x+b)>0.).float().mean(1),
           margin.sum(1),a.energy(y-total(stem)),m1.mean(1),m2.mean(1),prior[:,0],
           h[:,-5],gain.mean(1),h[:,-4],h[:,-3],r1.mean(1),r2.mean(1)),1)
    return pred,report
