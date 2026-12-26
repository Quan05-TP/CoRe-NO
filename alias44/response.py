"""Transport an unobserved increment, varying the action during inference.

All structural choices are based on exterior values and the query
locations. Risk and acceptance are development heuristics for the new
composite actions. Their calibration must be measured out of sample.
"""
import torch
from design43 import continuum as U,aperture as A
from . import operator_bank as B,design as D,causal as K,ambiguity as M


def blur(x):
    a=x-x[:,:1]
    h=a-a.mean(1,True)
    return A.rms(h),h/A.rms(h)


def combine(measured,y,risk,logit,acoustic,advection,rule="Learned"):
    field,wave,w=acoustic
    flow,_,wd=advection
    scale,a=blur(measured)
    kurt=a.pow(4).mean(1,True)
    pp,n,k,h,high,eps=w.split(1,1)
    ps=pp.clamp_min(1.e-12)
    freq=h/ps
    short=high/ps
    trusted=logit.sigmoid()
    # The power and propagation laws supply proposals. In particular,
    # a high-power but very short wave has a low effective range.
    diffuse=pp*torch.sigmoid((freq-.6)*7.)*torch.sigmoid(2.*(4.-kurt))
    wa=diffuse*((.82-.62*short)*torch.sigmoid((1.95-risk[:,:1])*2.2)+.135)
    active=torch.sigmoid(30.*(A.rms(flow)/scale-.1))
    mobile=torch.sigmoid(7.*(A.rms(flow)/A.rms(y)-.55))
    wt=.4*(1.-pp)*wd[:,:1]*active*mobile
    null=n*wd[:,1:2]
    use=torch.ones_like(null)
    if rule=="NoWave":wa=wa*0.
    if rule=="NoFlow":wt=wt*0.
    if rule=="Censor":use=torch.sigmoid((.12-null)*50.)
    if rule=="Free":trusted=trusted*0.+1.
    if rule=="NegPhase":wave=-wave
    if rule=="OnlyWave":return wave,pp
    if rule=="Spectrum":return field,1.-n
    if rule=="Sweeping":return flow,1.-wd[:,1:2]
    if rule=="Raw":return y,torch.ones_like(pp)
    if rule=="Likelihood":return y*trusted,trusted
    if rule=="Mix":return pp*wave+(1.-pp)*flow,1.-null
    if rule=="Calm":use=(1.-null)
    if rule=="Allow":use=torch.sigmoid((.25-null)*25.)
    if rule=="Close":use=torch.sigmoid((.055-null)*135.)
    if rule in ("Resonant","Reverberant"):use=torch.sigmoid((.12-null)*50.)
    if rule=="Resonant":wa=pp*torch.sigmoid((4.2-kurt)*2.)*(.94-.29*short)
    if rule=="Reverberant":wa=pp*(.96-.11*short)
    if rule=="BalancedMix":wa=pp*.5
    if rule=="HighBand":
        wa=pp*torch.sigmoid((4.45-kurt)*2.)*(.93-.11*short)
        use=1.-null
    if rule=="Amplify":
        wa=pp*(.95-.15*short)
        use=torch.sigmoid((.07-null)*100.)
        wave=1.15*wave
    v=(1.-wa)*trusted*y+wa*wave
    z=(1.-wt)*v+wt*flow
    valid=((1.-wt)*((1.-wa)*trusted+wa)+wt)*use
    return z*use,valid


class Reader(K.Reader):
    def __init__(self,bank,key="Resolve",strength=.35,prepare=True):
        super().__init__(bank,key)
        self.strength=strength
        self.rule="Learned"
        self.acquisition="full"
        if prepare:
            self.prepare(bank.device if bank is not None else "cpu")

    def prepare(self,device):
        # No training statistics or observational data used.
        # Construction in the factory is charged to the clock.
        self.arms=B.bank(device)
        self.prefix=D.params(device)
        self.flow=B.bank(device,"sweep")
        self.terms=M.params(self.prefix,device)

    def decide(self,x):
        d=super().decide(x)
        if self.training or self.strength==0:return d
        if self.acquisition=='known':z,p,_=D.first(x,self.prefix,self.arms)
        else:z,p=M.first(x,self.prefix,self.terms,self.acquisition)
        return d+self.strength*p*z

    def second(self,x,a,first):
        d=super().second(x,a,first)
        if self.training or self.strength==0:return d
        if self.acquisition=='known':z,p,_=D.second(x,a,first,self.prefix,self.arms)
        else:z,p=M.second(x,a,first,self.prefix,self.terms,self.acquisition)
        return d+self.strength*p*z

    def estimate(self,x,raw,j):
        y,views,r=U.Reader.estimate(self,x,raw,j)
        if self.training:return y,views,r
        c,v,s=self.witness.odds(x)
        a=torch.cat([x,raw],1)
        wave=B.solve(a,j,self.arms)
        adv=B.solve(a,j,self.flow,2.)
        z,t=combine(a,y,r,v,wave,adv,self.rule)
        q=(t*r[:,:1].sigmoid()).clamp(.00001,.99999)
        return z,views+(z-y)[:,None],torch.cat([torch.logit(q),t*r[:,1:]],1)
