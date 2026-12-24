"""Distinguish recoverable changes from changes with plausible phase.

Fit independent exterior-only linear probes of response coordinates on
two training subfolds. Use one subfold to predict the opposite subfold.
Build a whitened decomposition of *coherent signed energy*. The same
exterior observation can support some modes of the target and leave
others undetermined. The readout changes with the inferred measurement
law, not the system label. Geometry is shared by both layouts and all
systems, scores and operators are fitted separately.
"""
from functools import lru_cache
import torch,numpy as np
from torch import nn
from observatory.h15 import operator
from observatory.h15.source import norm,rms
from observatory.h22 import sector,balance,bank,reveals
from . import origin as O, evidence as E, transport as T

RULES=("Witness","Unseen","FrozenAxes","NoKernel","NoTrust","Reversed","RandomWitness",
       "BlindSignal","Margins","NoAdded","Trial","RiskOnly","Common","PlainScale")


def features(z,m):
    r=rms(z[:,:8]-z[:,8:16])
    v=(z@m.motion.to(z)).reshape(len(z),4,75)
    size=rms(v)
    u=v/(size+.012)
    # Linear and signed mixed products can both be informative for
    # coherent waves with global polarity and for thermal profiles.
    a,b,c,d=u.unbind(1)
    raw=torch.cat([z,c,d,(b*c).clamp(-5.,5.),(c*d).clamp(-5.,5.),
                  r,r.log1p(),size.squeeze(2),z[:,:1]*0.+1.],1)
    return raw


@lru_cache(None)
def test_vectors():
    # Columns are functions of 5 x 10 x 10 fields. Use linear traces
    # to select a span, then orthonormalize before measuring coherence.
    sphere=torch.eye(500,dtype=torch.double)
    latent=sphere[:,bank.CENTER]
    rays=O.relay.apertures("cpu")
    roi,rings=O.relay.regions("cpu")
    y=sphere.view(500,5,100)
    phase=O.time_coordinates(y)[:,rays]
    # Four rays across each face. Preserve the transverse mean and
    # the first odd variation at every depth in both quadratures.
    u=phase.view(500,4,4,5,2)
    d=torch.tensor([-1.5,-.5,.5,1.5],dtype=torch.double)
    even=u.mean(2)
    odd=(u*d[None,None,:,None,None]).mean(2)
    w=[u.flatten(1)for u in (latent,even,odd,y@roi)]
    core=torch.cat(w,1)
    # Two sign-invariant rotations of an orthonormal span give the
    # same operator. A full SVD only discovers the range of geometry.
    q,a,h=torch.linalg.svd(core,full_matrices=False)
    return q[:,a>1.e-8]


def transfer(X,Y,penalty=.15):
    # Cross-fold predictability of the *signed* output directions. To
    # avoid within-quartet leakage the two subfolds split at block level.
    if len(X)%64:raise ValueError("block")
    which=(torch.arange(len(X),device=X.device)//32)%2
    G=X.T@X/len(X)
    eye=torch.eye(len(G),device=X.device,dtype=X.dtype)
    reg=eye*penalty
    hidden=torch.zeros_like(Y)
    for j in range(2):
        x,y=X[which!=j],Y[which!=j]
        beta=torch.linalg.solve(x.T@x/len(x)+reg,x.T@y/len(x))
        hidden[which==j]=X[which==j]@beta
    A=Y.T@Y/len(Y)
    B=(Y-hidden).T@(Y-hidden)/len(Y)
    return A,B,torch.linalg.solve(G+reg,X.T@Y/len(X))


def spectrum(A,B,scale=.06):
    """Solve K u = lambda C u using raw signed costs.

    A = E[yy'], B = E[(y-m)(y-m)']. A-B >0 on an axis iff the
    frozen predictor m has lower squared error than zero on that axis.
    """
    n=A.shape[0]
    unit=A.trace().clamp_min(1.e-12)/n
    C=A+torch.eye(n,device=A.device,dtype=A.dtype)*unit*scale
    L=torch.linalg.cholesky(C)
    F=torch.linalg.solve_triangular(L,torch.eye(n,dtype=L.dtype,device=L.device),upper=False)
    cost=F@(A-B)@F.T
    u,Q=torch.linalg.eigh((cost+cost.T)*.5)
    W=F.T@Q
    V=Q.T@L.T
    return u,W,V


@torch.no_grad()
def derive(m,d,kind):
    Q=test_vectors().to(d["fit"][0][0].device)
    E0=Q.T[:,bank.CENTER]
    # Preserve the center endpoint. It is contained in the column span
    # by construction, even if some phase or scale directions repeat it.
    records=[]
    for j in range(6,16):
        x=d["fit"][j][0][:4096].double()
        total=len(x)
        z,s=norm(x)
        X=features(z,m)
        y=d["aux"][j][:total].double()/s
        v=rms(z[:,:8]-z[:,8:16])
        unit=(.008+.51*v+.15*torch.sqrt(v))
        y=((y/unit).clamp(-8.,8.))@Q
        A,B,P=transfer(X,y)
        u,W,V=spectrum(A,B)
        # A positive threshold is conservative for an estimated
        # generalized eigenproblem. It is not a significance threshold.
        t=((u-.14)/.43).clamp(0.,1.)
        if kind=="RandomWitness":
            t=t[torch.randperm(len(u),generator=torch.Generator().manual_seed(79311+j))]
        if kind=="Reversed":t=1.-t
        if kind=="NoTrust":t=t*0.+1.
        H=W@(t[:,None]*V)
        pred=P@H
        trained=H@E0
        support=(E0.T@A@E0).diagonal().sum()
        # Contrast cost and coverage for the main target alone.
        gram=trained.T@A@trained
        size=gram.trace()/support.clamp_min(1.e-9)
        stable=(t>0).double().mean()
        if kind=="BlindSignal":pred=pred.roll(17,0)
        records.append((u,t,trained,pred@E0,stable,size))
    lam,wt,acts,maps,claim,energy=map(torch.stack,zip(*records))
    return dict(lambda_=lam.float(),relevance=wt.float(),project=acts.float(),
                output_map=maps.transpose(0,1).reshape(maps.size(1),-1).float(),
                coverage=claim.float(),energy=energy.float(),space=Q.float(),coordinate=E0.float())


def signals(z,m):
    r=rms(z[:,:8]-z[:,8:16])
    unit=.008+.51*r+.15*r.sqrt()
    p=E.beliefs(z,m)[0][:,6:]
    prior=(features(z,m)@m.output_map).view(len(z),10,16)
    if m.variant=="Common":p=p*0.+.0625
    signal=(prior*p[:,:,None]).sum(1)
    return signal*unit,p,unit,prior


class Witness(sector.Model):
    def __init__(self,mode,data,kind="Witness",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,data["fit"],"Sector",h,k,depth)
        del self.map
        self.mode=mode
        self.variant=kind
        self.out=nn.Linear(4*h,500)
        self.out.weight.data.mul_(.12)
        self.out.bias.data.zero_()
        operator.register(self,E.make(mode,data["fit"]))
        operator.register(self,derive(self,data,kind))
        # Orient the 16 signed coordinates together with the 75 readings.
        permutation=self.order[:,self.central]-400
        pos=torch.arange(100,device=permutation.device)
        perm=((permutation//10-3)*4+permutation%10-3)
        if not (perm.sort(1).values==pos[:16][None]).all():raise ValueError("receiver symmetry")
        self.register_buffer("undo",perm.argsort(1))
        self.context=nn.Linear(16,h,bias=False)
        self.context.weight.data.mul_(.33)
        self.offset=nn.Linear(20,h,bias=False)
        self.offset.weight.data.mul_(.08)
        self.trust=nn.Sequential(nn.Linear(52+2*h+10+8,64),nn.SiLU(),nn.Linear(64,12))
        self.adjust=nn.Sequential(nn.Linear(52+10+5,48),nn.SiLU(),nn.Linear(48,2))
        self.adjust[-1].weight.data.mul_(.05)
        self.adjust[-1].bias.data.zero_()

    def estimate(self,z):
        x,info,rate=self.coordinates(z)
        w,a,b=self.routing(info)
        s,q,u,prior=signals(z,self)
        texture=s-s.mean(1,keepdim=True)
        abs_s=rms(s)
        z0=(s/(abs_s+.23*u))[:,self.undo]*self.sign[None,:,None]
        view=self.context(z0)
        weights=self.offset(torch.cat([q*self.coverage,q*self.energy],1))
        if self.variant in ("NoKernel","FrozenAxes","RiskOnly"):view=view*0.
        if self.variant=="RiskOnly":weights=weights*0.
        h=sector.lifted(x+view+weights[:,None],2.*a)
        for layer in self.layers:h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        full=T.deorient(self.out(balance.lift(h,b)),self.order,self.sign,w)*rate
        raw=full[:,self.central]
        base=s.mean(1,keepdim=True)
        quality=torch.cat((abs_s/u,rms(texture)/u,base/u,rms(raw)/u,
                (s*raw).mean(1,keepdim=True)/(abs_s*rms(raw)+.0001*u.square())),1)
        latent=torch.cat((info,q,quality),1)
        g=self.adjust(latent).tanh()
        if self.variant in ("FrozenAxes","NoAdded","RiskOnly"):g=g*0.
        new=raw+g[:,:1]*base+g[:,1:]*texture
        full=full.index_copy(1,self.central,new)
        stat=torch.cat((latent,h.mean(1),h.square().mean(1).clamp_min(1.e-8).sqrt(),
                    w,rate,rms(new)/u),1)
        return full,self.trust(stat.detach()),s,q,u

    def read(self,z):return self.estimate(z)[0]


def loss(m,z,y,n):
    f,c,s,q,u=m.estimate(z)
    r=rms(z[:,:8]-z[:,8:16])
    err=reveals.joint_error
    a=f[:,m.central]
    t=y[:,:16]
    v=f[-n:].view(n,5,100)
    target=y[-n:,16:516].reshape_as(v)
    g=err(a,t,r)+.29*err(v,target,r[-n:,None])+.0725*err(v[:,2:]-v[:,1:-1],target[:,2:]-target[:,1:-1],r[-n:,None])
    before=f.detach().reshape(len(z),5,100)[:,-2,m.central-400]
    goals=O.other(before,a.detach(),t)
    g=g+.028*((c[:,:6]-goals).square().mean()+nn.functional.binary_cross_entropy_with_logits(c[:,6:],(goals>0.).float()))
    if m.variant in ("NoAdded","RiskOnly"):return g
    # On the dense labels, hold the inferred law assignment fixed. Route
    # gradients onto signed response directions that were predictable on
    # an independent training subfold. The true source ID is never used here.
    error=(v-target).flatten(1)
    axis=error@m.space
    readout=(q[-n:]@m.project.view(10,-1)).view(n,-1,16)
    concentrated=(axis[:,None,:]@readout).squeeze(1)
    alternative=(error[:,m.central]-concentrated)
    reliable=rms(concentrated)
    ambiguous=rms(alternative)
    weight=r[-n:]
    denom=rms(t[-n:])+.22*(weight+.00003).sqrt()+.1*weight
    if m.variant=="Unseen":reliable=ambiguous
    if m.variant=="Margins":
        reliable=nn.functional.relu(reliable-.25*ambiguous.detach())
    scale=.44 if m.variant=="Trial"else .23
    if m.variant=="PlainScale":return g+scale*rms(error[:,m.central]).div(denom).mean()
    return g+scale*(reliable/denom).mean()
