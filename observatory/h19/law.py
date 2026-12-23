"""Latent propagation laws estimated on the quotient by offset and scale.

Each component is a lagged linear transfer with its own distribution of
exterior trace directions. Learn the models by soft assignments using
the trace alone. A trainable nonlinear network can undo the linear
prediction. All latent alternatives are fitted to a single pooled bank.
"""
import torch
from torch import nn
from ..h15 import reader,operator,orbit
from ..h15.source import norm,rms
from ..h17 import ascent
from . import evidence,candidates


def precision(C,l2=.004):
    # Trace-one normalization removes the multiplicative ambiguity.
    k,d,_=C.shape
    C=C.double()
    C=C/C.diagonal(dim1=1,dim2=2).mean(-1)[:,None,None].clamp_min(1.e-7)
    C=C+torch.eye(d,device=C.device)*l2
    return torch.linalg.inv(C),torch.linalg.slogdet(C).logabsdet


def radial_energy(u,P):
    return ((u@P)*u).sum(2).T.clamp_min(.00001)/u.size(1)


def posterior(det,w,energy,dim,temperature=1.):
    score=-.5*(det+dim*energy.log())
    return (score/temperature+w.log()).softmax(-1)


def law(u,H,r,steps=9):
    # Tyler's scatter iteration inside EM for an angular central Gaussian.
    # Use a tempered likelihood and a small trace-normalized ridge. The
    # row budget and iteration count do not depend on any test examples.
    u,H,r=u.double(),H.double(),r.double()
    pooled=u.T@u/len(u)
    n,d=u.shape
    for step in range(steps+1):
        scale=r.sum(0)
        if not step:e=r
        else:e=r/energy
        C=((e.T[:,:,None]*u).transpose(-1,-2)@u)/scale[:,None,None].clamp_min(1.)
        P,L=precision(C+.003*pooled)
        w=(scale+1.)/(n+len(scale))
        if step==steps:break
        energy=radial_energy(u,P)
        r=posterior(L,w,energy,d,temperature=2.)
    # Conditional mean in common gain units, regularized independently
    # of likelihood regularization. Count uncertain assignments fractionally.
    X=r.T[:,:,None]*u
    S=(X.mT@u)/scale[:,None,None].clamp_min(1.)
    T=(X.mT@H)/scale[:,None,None].clamp_min(1.)
    A=torch.linalg.solve(evidence.ridge(S,.02),T)
    return P,L,w,A


def gain(z,d):
    return (rms(z@d)+.002).pow(.73)


@torch.no_grad()
def bank(plan,data,k):
    q=evidence.coordinates(plan)[0]
    d=orbit.rates(plan)
    if len(data["fit"])==1 and len(data["fit"][0][0])==75:
        P=torch.eye(74,dtype=torch.float64)[None].expand(k,-1,-1)
        L=torch.zeros(k)
        w=torch.ones(k)/k
        A=torch.zeros(k,74,16,dtype=torch.float64)
    else:
        size=min(4096,min(len(x)for x,y in data["fit"]))
        sub=[]
        for x,y in data["fit"]:
            ix=(torch.arange(size,device=x.device,dtype=torch.long)*len(x))//size
            sub.append(torch.cat((x[ix],y[ix,:16]),1))
        xy=torch.cat(sub,0)
        q=q.to(xy.device)
        z,s=norm(xy[:,:75])
        v=xy[:,75:]/s/gain(z,d.to(z.device))
        v=v/(1.+rms(v).square()*.12).sqrt()
        a=candidates.routes(candidates.signatures(z,d.to(z.device)),k)
        P,L,w,A=law(z@q.float(),v,nn.functional.one_hot(a,k))
    R=q@P@q.T
    return dict(transfer=torch.cat((R,q@A),2).transpose(0,1).flatten(1).float().cpu(),
                logdet=L.float().cpu(),mass=w.float().cpu())


class Law(ascent.Flow):
    def __init__(self,name,kind,data,h=192,k=8):
        plan=reader.geometry(name)
        super().__init__(plan,data["fit"],reader.group(name),"Free",h)
        self.rule=kind
        self.action=None
        self.k=k
        operator.register(self,bank(plan,data,k))
        operator.register(self,dict(inv=self.output.argsort(1)))
        self.adjust=nn.Sequential(nn.Linear(3*k,64),nn.SiLU(),nn.Linear(64,2*k+1))
        self.adjust[-1].weight.data.mul_(.08)
        self.adjust[-1].bias.data.zero_()
        self.enc=nn.Linear(4*self.s+12+3*k+32,h)

    def components_of_law(self,z):
        R,T=(z@self.transfer).view(len(z),self.k,-1).split((75,16),-1)
        e=(R*z[:,None]).sum(-1).clamp_min(.00001)/74.
        score=-.5*(self.logdet+74.*e.log())
        relative=(score-score.amax(-1,keepdim=True)).clamp_min(-100.)
        stat=torch.cat([.04*relative,.25*e.log(),.25*rms(T)[:,:,0].log()],-1)
        if self.rule=="Blind"or self.action=="blind":stat=stat*0
        a,b,c=self.adjust(stat).split((self.k,self.k,1),-1)
        prior=.2*relative+self.mass.log()
        if self.rule in ("Free","Blind")or self.action=="free":prior=0.*prior
        if self.rule=="Reverse"or self.action=="reverse":prior=-prior
        if self.rule=="Bayes"or self.action=="bayes":a,b=0.*a,0.*b
        A=(a+prior).softmax(1)
        B=(b+prior).softmax(1)
        if self.rule=="Blind"or self.action=="blind":A,B=A*0+1./self.k,B*0+1./self.k
        F=torch.stack((A,B),1)@T
        if self.rule=="NoPhase"or self.action=="nophase":F=0.*F
        return F,stat,c

    def encode(self,z):
        F,stat,shift=self.components_of_law(z)
        residual,s=ascent.P.groups((z@self.filter).view(len(z),4,-1))
        rate=rms(z@self.rate)
        pilot=rms(z[:,:8]-z[:,8:16])
        power=torch.cat((s,rate,pilot),1)
        power=torch.cat((power,.25*power.log()),1)
        direction=self.redirect(power).view(len(z),3,4).tanh()*.36
        ext,f,r,g=residual.unbind(1)
        signals=torch.stack([z,(f-r)*.67+ext*.4,(g+f+r)*.53+ext*.32],1)
        signals=signals+direction@residual
        orient=(signals@self.mat).view(len(z),3,self.g,self.s).transpose(1,2).flatten(2)
        laws=F[:,None].expand(-1,self.g,-1,-1).gather(3,self.inv[None,:,None].expand(len(z),-1,2,-1))
        extra=laws.flatten(2)*self.sign[None,:,None]
        joint=torch.cat((power,stat),1)
        h=self.enc(torch.cat([orient,self.mask.expand(len(z),-1,-1),
                             joint[:,None].expand(-1,self.g,-1),extra],-1))
        for layer in self.layers:h=layer(h)
        return h,((rate+.002).pow(.73)*(.45*shift.tanh()).exp())[:,None]
