"""Learn a material-dependent clock from agreement of phase at other stations.

Estimates a range of rates from exterior *change*. Complex phase velocity
is shared between all sites in each oriented frame, including the query.
Scores consume leave-station-out information and distance-ordered residuals.
"""
import numpy as np,torch,math
from torch import nn
from . import modes
from observatory.h15 import laws,innovation,coherence,orbit,quotient,layout
from observatory.h15.source import norm,rms
from observatory.h15.operator import register

def slabs(plan,group):
    q=quotient.geometry(plan,group==8)
    pos=q[:,:2]
    t=-q[:,2].contiguous()
    lag,keys=torch.unique(t,sorted=True,return_inverse=True)
    # Space and time are applied in separate steps so the time map can
    # change from query to query without forming an N x 75 x 75 matrix.
    k=torch.nn.functional.one_hot(keys,num_classes=len(lag)).float()
    return pos,lag,k

def spectral(k):
    ori=torch.arange(k)
    r=ori%4
    phi=math.pi*((ori.float()+.5)*.75487766%1.)
    mag=.32*2**(.93*r.float())
    pos=torch.stack([mag*phi.cos(),mag*phi.sin()],1)
    return pos,r

class Clock(nn.Module):
    def __init__(self,plan,g,group,variant="Full",k=32,h=192,depth=4):
        super().__init__()
        self.variant=variant
        M,out,sign=coherence.legs(plan,group)
        space,times,step=slabs(plan,group)
        self.g,self.s=group,M.size(1)
        self.k=k
        self.nt=len(times)
        base,band=spectral(k)
        u=innovation.increments(plan,g,"Causal")[0].cpu()
        v=innovation.increments(plan,g,"Reverse")[0].cpu()
        w=modes.innovations(plan,g)[:1].squeeze(0)
        L=torch.stack([u,v,w],1).flatten(1)
        R=torch.as_tensor(layout.CENTER-9.5,dtype=torch.float32)
        phi=modes.wave(space,base)
        transfer=step[:,:,None,None]*phi[:,None]
        ref=modes.wave(R,base)
        register(self,dict(out=out,sign=sign,table=M.flatten(0,1).T,
            mask=M.abs().sum(-1),basis=laws.dct(),lag=times+1.5,table0=L,
            design=transfer.flatten(1),center=ref,rate=orbit.rates(plan),pos=base,
            band=band,bandtable=nn.functional.one_hot(band,4).T.float()))
        self.hidden=nn.Linear(4*self.s+10,h)
        self.stem=coherence.Pool(h,True)
        self.dynamics=nn.Linear(h,20)
        self.dynamics.bias.data.zero_()
        self.dynamics.weight.data.mul_(.12)
        self.read_phase=nn.Linear(6*k,h)
        self.read_phase.weight.data.mul_(.52)
        self.layers=nn.ModuleList([coherence.Pool(h,True)for _ in range(depth-1)])
        self.mixture=nn.Linear(h,k*2)
        self.final=nn.Linear(h,32)
        self.mixture.bias.data.zero_()
        self.mixture.weight.data.mul_(.07)
        self.final.bias.data.zero_()
        self.final.weight.data.mul_(.14)
        self.logscale=nn.Parameter(torch.zeros(4))

    def clock(self,h):
        # Conditions select both a signed velocity and a spectrum of rates.
        # This is an effective phase model, not a physical speed estimator.
        y=self.dynamics(h).view(len(h),self.g,5,4)
        if self.variant=="Static":y=y*0.
        if self.variant=="Single":y=y.mean(-1,keepdim=True).expand_as(y)
        t,vx,vz,decay,drift=(y@self.bandtable).unbind(2)
        q=self.pos
        scales=self.logscale
        if self.variant=="Single":scales=scales.mean().expand_as(scales)
        rate=.19*((scales@self.bandtable)+.84*t.tanh()).clamp(-2.,1.3).exp()
        signed=rate*q.norm(dim=-1)+.34*vx.tanh()*q[:,0]+1.32*vz.tanh()*q[:,1]
        if self.variant=="Stationary":signed=rate*q.norm(dim=-1)
        damping=.04*nn.functional.softplus(decay+.5*drift)
        return signed,damping

    def transport(self,z,h):
        r=self.design
        n=len(z)
        t,w=self.clock(h)
        raw=(z@r).view(n,self.g,self.nt,self.k,2)
        lag=self.lag[:,None]
        phase=t[:,:,None]*lag
        mat=torch.stack([phase.cos(),phase.sin()],-1)
        if self.variant=="NoPhase":
            mat=mat*0.
        y=modes.multiply(raw,mat)
        decay=(-w[:,:,None]*lag).exp()
        c=y*decay[...,None]
        # Real temporal increment from the difference of the two receivers.
        delta=2.*torch.sin(.5*t)
        return c,delta

    def components(self,z):
        n=len(z)
        r=rms(z@self.rate)
        trial=(z@self.table0).view(n,3,75)
        energy=rms(trial)
        v=rms(z[:,:8]-z[:,8:16])
        a=torch.cat([r,v,energy.squeeze(-1)],1)
        stats=torch.cat([a,.25*a.log()],1)
        earlier,later,loo=(trial/(energy+.05)).unbind(1)
        probes=torch.stack([z,loo,(earlier-later)*.707+.32*(earlier+later)],1)
        x=(probes@self.table).view(n,3,self.g,self.s).transpose(1,2)
        y=self.hidden(torch.cat([x.flatten(2),self.mask.expand(n,-1,-1),stats[:,None].expand(-1,self.g,-1)],2))
        h=self.stem(y)
        spectrum,delta=self.transport(.2*x[:,:,1]+.8*x[:,:,0],h)
        a=spectrum[:,:,:2].sum(2)*.19
        b=spectrum[:,:,2:].sum(2)*.16
        cross=modes.multiply(a,modes.conj(b))
        c=cross/(1.+cross.detach().square().sum(-1,keepdim=True).sqrt())
        h=h+self.read_phase(torch.cat([a,b,c],-1).flatten(2))
        for layer in self.layers:h=layer(h)
        # Both spatial and temporal contributions share phase frequency.
        coeff=self.mixture(h).view(n,self.g,self.k,2)
        signal=modes.multiply(a+b,coeff)
        phase=torch.stack([-signal[...,1],signal[...,0]],-1)
        wave=((phase*delta[...,None]).flatten(2)@self.center.flatten(1).T)/math.sqrt(self.k)
        estimate,conf=self.final(h).chunk(2,-1)
        if self.variant=="Only":estimate=estimate*0.
        if self.variant=="NoTransport":wave=wave*0.
        pred=(estimate@self.basis.T)+wave
        ix=self.out.expand(n,-1,-1)
        v=pred.gather(2,ix)*self.sign[None,:,None]*(r+.002)[:,None].pow(.73)
        mass=conf.gather(2,ix).softmax(1)
        return (v*mass).sum(1),v,mass
    def forward(self,z):return self.components(z)[0]
