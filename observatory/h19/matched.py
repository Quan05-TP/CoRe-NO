"""Select common and directed responses using trace evidence in a single reader."""
import torch
from torch import nn
from ..h15 import reader,operator,orbit,coherence
from ..h15.source import rms
from ..h17 import propagation as P,ascent
from ..h18 import advance,aperture
from . import candidates


class Matched(P.Path):
    def __init__(self,name,kind,data,h=192,k=8):
        nn.Module.__init__(self)
        self.kind,self.k=kind,k
        self.g=reader.group(name)
        plan=reader.geometry(name)
        m,out,sign=coherence.legs(plan,self.g)
        self.s=m.size(1)
        if len(data["fit"])==1 and len(data["fit"][0][0])==75:
            d=candidates.nominal(plan,k)
        else:
            C,q,rate=candidates.sum_rows(data,plan,k,kind)
            d=candidates.restrictions(C,q)
        last=torch.arange(500).view(5,10,10)[-1,3:7,3:7].flatten()
        f=ascent.choose(plan,data["fit"])
        operator.register(self,dict(**d,filter=f,rate=orbit.rates(plan),mat=m.flatten(0,1).T,
               mask=m.abs().sum(2),sign=sign,inv=out.argsort(1),output=out,
               central=last,order=P.mapping(self.g)))
        self.evidence=nn.Sequential(nn.Linear(5*k+14,80),nn.SiLU(),nn.Linear(80,4*k+3))
        self.evidence[-1].weight.data.mul_(.11)
        self.evidence[-1].bias.data.zero_()
        self.enc=nn.Linear(5*self.s+5*k+14+32,h)
        self.layers=nn.ModuleList([coherence.Pool(h,True)for _ in range(4)])
        self.map=ascent.Distribution(h,32,"Joint")if kind!="Free"else P.Free(h)

    def encode(self,z):
        b=len(z)
        c,y,feats,prior=candidates.identify(z,self.projection,self.residual,self.offset)
        a,v=P.groups((z@self.filter).reshape(len(z),4,75))
        rate=rms(z@self.rate)
        pilot=rms(z[:,:8]-z[:,8:16])
        mean=rms(z[:,:8])
        power=torch.cat((v,rate,pilot,mean),1)
        if self.kind=="Blind":feats=0.*feats
        stat=torch.cat([feats,power,.25*power.log()],1)
        logits=self.evidence(stat)
        weights=logits[:,:4*self.k].reshape(len(z),4,self.k)
        if self.kind in ("Flat","Blind"):prior=prior*0.
        mix=(weights+.18*prior[:,None]).softmax(-1)
        if self.kind=="Uniform":mix=mix*0.+1./self.k
        modifiers=logits[:,-3:].tanh()
        # Conditional station residuals are signed surprises measured
        # relative to the current latent speed assignment.
        raw=(mix[:,:2]@c)
        candidate=mix[:,2:]@y
        if self.kind in ("NoLaw","Blind"):candidate=0.*candidate
        joint=raw/(.01+rms(raw))
        if self.kind in ("NoPrecision","Blind"):joint=0.*joint
        ext,first,last,other=a.unbind(1)
        x=torch.stack([z,(first-last)*.67+ext*.4,(other+first+last)*.53+ext*.32,
                       joint[:,0]+.51*joint[:,1]*modifiers[:,0:1]],1)
        orient=(x@self.mat).view(b,4,self.g,self.s).transpose(1,2).flatten(2)
        yr=candidate/(.019+rms(candidate))
        slots=yr[:,None].expand(-1,self.g,-1,-1).gather(3,self.inv[None,:,None].expand(b,-1,2,-1))
        extra=slots.flatten(2)*self.sign[None,:,None]
        state=self.enc(torch.cat([orient,self.mask.expand(b,-1,-1),
                      stat[:,None].expand(-1,self.g,-1),extra],2))
        for layer in self.layers:state=layer(state)
        return state,((rate+.002).pow(.73)*(.53*modifiers[:,1:2]).exp())[:,None]
