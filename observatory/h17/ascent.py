"""Resolve observation-dependent coherence with a small set of latent branches.

The propagation operator integrates a random spreading rate, an uncertain
directed arrival and a zero-wavenumber (mixed) component. Stagewise
calibration of posterior contrast is evaluated separately from raw fits.
"""
from . import propagation as P,refract as R
from ..h15 import orbit,reader,operator,innovation,laws,coherence
from ..h15.source import norm,rms
from ..h16 import modes
import torch,numpy as np, math
from torch import nn

class Distribution(nn.Module):
    """A conditional quadrature of coherent and mixed transfer functions.

    For every trace and each pair of transverse scales, the latent
    branch is drawn once. Marginalizing over the branch after a path
    differs from mixing the transition kernel independently at each hop.
    """
    def __init__(self,h,k,kind):
        super().__init__()
        self.kind=kind
        self.k=k
        self.exc=nn.Linear(h,4*k)
        self.resolve=nn.Linear(h,4*k)
        self.drift=nn.Parameter(torch.zeros(k,3))
        self.spread=nn.Parameter(torch.zeros(k))
        self.exc.bias.data.zero_()
        self.exc.weight.data.mul_(.11)
        self.resolve.weight.data.mul_(.15)
        self.resolve.bias.data.zero_()
        self.resolve.bias.data[:k]=.26
        p=P.locations()
        a,r=P.harmonics(k)
        # Translation of a waveform in distance and time. Both spectral
        # slopes are signed, allowing reflected and incident fields.
        f=torch.cos(math.pi/10*(a[:,:,None]*p[:,1]))
        operator.register(self,dict(f=f,prior=r,depth=p[:,2],t=p[:,0],unit=a))
    def transfer(self):
        k,w,r=(self.prior+.63*self.drift.tanh()).unbind(1)
        angle=torch.stack([k,w],1)
        damp=.09*torch.sigmoid(self.spread)
        # A conditional superposition of a coherent branch, a faster
        # coherent branch and an angular mode with no normal phase.
        if self.kind=="NoDistance":angle=angle*0
        phase=angle[None,:,:,None]*self.depth
        time=r[None,:,None,None]*self.t
        attenuation=damp[None,:,None,None]*self.depth
        real=time-phase
        slow=time*.43-phase*.6
        mixed=time*.68+phase*0
        phase=torch.cat((real,slow,mixed),0)
        if self.kind=="Faded":phase=phase*0
        e=torch.exp(-attenuation)
        return torch.stack([e*phase.cos(),-e*phase.sin()],3)
    def dictionary(self):
        # [branch, normal eigenvector, transverse channel, pair, quadrature, space]
        q=self.transfer().transpose(1,2)[:,:,None]
        return (q*self.f.transpose(0,1)[None,None,:,:,None,:]).reshape(24*self.k,-1)/math.sqrt(self.k)

    def factors(self,h):
        a,b=self.exc(h).reshape(*h.shape[:-1],2,self.k,2).unbind(-3)
        evidence=self.resolve(h).reshape(*h.shape[:-1],4,self.k)
        r=evidence[...,0,:].unsqueeze(-1)
        p=evidence[...,1:,:].softmax(-2)
        if self.kind=="NoMix":r=r*0.
        if self.kind=="Equal":p=p*0.+1/3
        if self.kind=="Ballistic":
            one=p[...,0,:]*0.+1.
            p=torch.stack([one,one*0.,one*0.],-2)
        c=(1.-r*r)/(1.+r*r)
        s=(2.*r)/(1.+r*r)
        amps=R.project(a,b,c,s)
        return amps,p

    def coefficients(self,h):
        amps,p=self.factors(h)
        return (amps.unsqueeze(-4)*p[...,None,:,None]).flatten(-4)

def choose(plan,data):
    # Estimate class-neutral station contrasts. Neither source bin labels
    # nor target metadata determine the posterior weights.
    g=innovation.products(data)
    res=modes.innovations(plan,g)
    return res.transpose(1,2).flatten(0,1).T.cpu()

class Flow(P.Path):
    def __init__(self,plan,data,g,kind,h=192,k=32):
        nn.Module.__init__(self)
        self.kind=kind
        self.g=g
        mat,out,sign=coherence.legs(plan,g)
        self.s=mat.size(1)
        last=torch.arange(500).view(5,10,10)[-1,3:7,3:7].flatten()
        operator.register(self,dict(filter=choose(plan,data),rate=orbit.rates(plan),
            mat=mat.flatten(0,1).T,mask=mat.abs().sum(2),order=P.mapping(g),central=last,
            output=out,sign=sign))
        self.enc=nn.Linear(4*self.s+12,h)
        self.layers=nn.ModuleList([coherence.Pool(h,True)for _ in range(4)])
        self.map=P.Free(h)if kind=="Free"else Distribution(h,k,kind)
        self.redirect=nn.Sequential(nn.Linear(12,48),nn.SiLU(),nn.Linear(48,12))
        self.redirect[-1].weight.data.mul_(.10)
        self.redirect[-1].bias.data.zero_()
    def encode(self,z):
        residual,s=P.groups((z@self.filter).view(len(z),4,-1))
        rate=rms(z@self.rate)
        pilot=rms(z[:,:8]-z[:,8:16])
        power=torch.cat((s,rate,pilot),1)
        power=torch.cat((power,.25*power.log()),1)
        direction=self.redirect(power).view(len(z),3,4).tanh()*.36
        if self.kind=="NoStation":direction=direction*0
        ext,f,r,g=residual.unbind(1)
        if self.kind=="NoStation":ext=ext*0
        signals=torch.stack([z,(f-r)*.67+ext*.4,(g+f+r)*.53+ext*.32],1)
        signals=signals+direction@residual
        orient=(signals@self.mat).view(len(z),3,self.g,self.s).transpose(1,2).flatten(2)
        h=self.enc(torch.cat([orient,self.mask.expand(len(z),-1,-1),
                             power[:,None].expand(-1,self.g,-1)],-1))
        for layer in self.layers:h=layer(h)
        return h,(rate+.002).pow(.73)[:,None]
    def observed(self,z):
        if self.kind=="Free":raise ValueError("no path prior")
        h,gain=self.encode(z)
        a,p=self.map.factors(h)
        D=self.map.dictionary()[:,self.central].reshape(3,-1,16)
        # Three interventions on a single trained model. An intervention
        # is a computational counterfactual, not a measured perturbation.
        y=torch.einsum("ngk,bki->ngbi",a.flatten(-3),D)
        y=y.gather(3,self.output[None,:,None].expand(len(z),-1,3,-1))
        paths=(y*self.sign[None,:,None,None]*gain[:,:,None]).mean(1)
        return paths,p.mean((1,3))

def build(name,kind,data):
    return Flow(reader.geometry(name),data["fit"],reader.group(name),kind)
