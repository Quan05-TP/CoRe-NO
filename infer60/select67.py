"""Selecting a response using whole-face transfer tests and hidden disagreement.

The core estimate is a correction to H53. No learned parameter, residual
statistic or activation is shared between target packets at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F
from reach53.frontier import centered
from reach53.gradient import Gradient,instruments
from reach53.operator import dense
from reach53.frames import objective_pair,risk
from reach53.origin import target
from .transfer67 import Transfer,COUNT,FEATURES
from .select65 import magnitude as norm

PRIMARY="CrossFace"
TRAIN=(PRIMARY,"NoSideTest","NoAnisotropy","NoVelocity","NoCorrection",
       "NoMoment","OnlyTransfer","NoReliability")
CHANNELS=("chance","expected","zero","anchor","transfer","concentration","uncertainty",
          "miss","reduction","motion","aligned","slope","gain","amplitude","spread",
          "best_test","time_signal","forecast_cost")
GLOBAL=14
LOCAL=FEATURES+10
LATENT=24


def cosine(a,b):
    return (a*b).mean(-1)/(norm(a)*norm(b)).clamp_min(1.e-10)


class Reader(nn.Module):
    def __init__(self,name=PRIMARY):
        super().__init__()
        assert name in TRAIN
        self.variant=name
        self.h53=Gradient("Gradient")
        self.library=Transfer()
        self.embed=dense(LOCAL+GLOBAL,56,LATENT)
        self.vote=dense(LATENT*2+GLOBAL,64,2)
        self.gate=dense(2*LATENT+GLOBAL+6,80,8)

    def geometry(self,g,edge):
        self.library.adapt(g,edge)

    def path(self,p):
        dc,init,base,scale,unit,logits,u=self.h53.path(p)
        plane,*stats=instruments(p,self.h53.banks)
        unit=unit.clamp_min(1.e-20)
        code=p[:,75].long()
        v=centered(p[:,:75]-p[:,:1])/unit
        a=centered(base.detach()/unit)
        b=centered(init.detach()/unit)
        c=centered(plane/unit)
        pilot=v[:,:27].reshape(-1,3,9)
        old,change=pilot[:,:,:8].diff(dim=1).unbind(1)
        rate=norm(change)
        def size(z):return norm(z).log1p()[:,None]
        group=torch.cat((torch.cat(stats,1).log1p(),size(v),size(a),size(b),size(c),
               size(a-c),size(change),size(old-change),size(centered(change)),
               (code[:,None]//6)/2.,(code[:,None]%6)/5.),1).clamp(-15.,15.)
        assert group.shape[1]==GLOBAL
        f,test,h=self.library(v,code)
        f=centered(f)
        wrong=norm(test.flatten(2))
        fail=norm(test).amax(-1)
        # Do not infer high confidence from absence of observable contrast.
        relative=wrong/(rate[:,None]+.03)
        worst=fail/(rate[:,None]+.03)
        if self.variant=="NoSideTest":
            wrong,fail,relative,worst=[q*0 for q in (wrong,fail,relative,worst)]
        if self.variant=="NoMoment":h=torch.cat([h[:,:,:3],h[:,:,3:]*0],2)
        if self.variant=="NoAnisotropy":allow=h[:,:,2]>.5
        elif self.variant=="NoVelocity":allow=h[:,:,1]<.01
        else:allow=h[:,:,0]>0.
        features=torch.stack((wrong.log1p(),fail.log1p(),relative.log1p(),worst.log1p(),
            norm(f).log1p(),norm(f-a[:,None]).log1p(),norm(f-c[:,None]).log1p(),
            cosine(f,a[:,None]),cosine(f,c[:,None]),cosine(f,b[:,None])),2)
        row=torch.cat((h,features,group[:,None].expand(-1,COUNT,-1)),2)
        m=self.embed(row)
        avg=(m*allow.unsqueeze(-1)).sum(1)/allow.sum(1,True)
        ctx=torch.cat((avg,group),1)
        vote,strength=self.vote(torch.cat((m,ctx[:,None].expand(-1,COUNT,-1)),2)).unbind(2)
        score=vote-relative.log1p()
        prob=score.masked_fill(~allow,-1.e4).softmax(1)
        # A transfer hypothesis contributes its predicted vector, not
        # its path label. Cancellation is meaningful even for high scores.
        def pool(q):return torch.bmm(prob[:,None],q).squeeze(1)
        def mean(q):return (prob*q).sum(1)
        chosen=f*(1.+.6*strength.tanh())[:,:,None]
        response=pool(chosen)
        spread=mean(norm(chosen-response[:,None]))
        mass=prob.square().sum(1)
        best=relative.masked_fill(~allow,1.e6).amin(1)
        ext=torch.stack((spread.log1p(),mass,norm(response).log1p(),
            norm(response-a).log1p(),best.log1p(),cosine(response,a)),1)
        z=self.gate(torch.cat((ctx,pool(m),ext),1))
        w=z[:,:5]
        if self.variant=="NoCorrection":w=torch.cat((w[:,:4],w[:,4:]*0.-1.e4),1)
        if self.variant=="OnlyTransfer":w=torch.cat((w[:,:1],w[:,1:4]*0.-1.e4,w[:,4:]),1)
        weights=w.softmax(1)
        mixed=torch.stack((a*0.,a,b,c,response),1)
        gain=.15+1.7*z[:,5:6].sigmoid()
        estimate=centered(torch.bmm(weights[:,None],mixed).squeeze(1)*gain)
        return dict(dc=dc,init=init,base=base,scale=scale,unit=unit,logits=logits,u=u,
            estimate=estimate,quality=z[:,6:],response=response,options=chosen,prob=prob,
            mean_error=mean(relative),best=best,spread=spread,weights=weights,
            motion=mean(h[:,:,1]),reduction=mean(h[:,:,4]-h[:,:,3]),var=mean(h[:,:,3]),
            rate=rate,gain=gain[:,0],mass=mass,alignment=cosine(estimate,a))

    def forward(self,p):
        z=self.path(p)
        return z["dc"]+z["estimate"]*z["unit"]

    def paired_loss(self,row):
        z=self.path(row[:,:77])
        unit,dc=z["unit"],z["dc"]
        y=row[:,77:]
        t,_=objective_pair(y,dc/unit,unit)
        def loss(f):
            _,guess=objective_pair(y,(dc+f)/unit,unit)
            return .8*risk(centered(t),centered(guess))+.2*risk(t,guess)
        with torch.no_grad():
            prob,angle=target(y,z["scale"],self.h53.r)
            measure=centered(y)/unit
            n=norm(measure)
            err=norm(z["estimate"]-measure)
            scale=(n+err).clamp_min(1.e-7)
            # A scaled proper loss for a *ratio of expectations*.
            ratio=n/scale
        nll=-(prob*z["logits"].log_softmax(1)).sum(1)
        angular=((z["u"]-angle[:,None]).square().mean(2)*prob[:,1:]).sum(1)
        common=.45*loss(z["init"])+.55*loss(z["base"])+.045*nll+.15*angular
        supervised=loss(z["estimate"]*unit)
        if self.variant!="NoReliability":
            hit=F.binary_cross_entropy_with_logits(z["quality"][:,0],(err<n).float(),reduction="none")
            confidence=F.binary_cross_entropy_with_logits(z["quality"][:,1],ratio,reduction="none")
            supervised=supervised+.02*hit+.04*scale.clamp(max=6.)*confidence
        if self.variant!="NoCorrection":
            supervised=supervised+.10*loss(z["response"]*unit)
        return (.44*common+.56*supervised).mean()


def explain(z):
    q=z["quality"].sigmoid()
    w=z["weights"]
    a=torch.stack([q[:,0],q[:,1],w[:,0],w[:,1],w[:,4],z["mass"],z["var"],
            z["mean_error"],z["reduction"],z["motion"],z["alignment"],w[:,3],z["gain"],
            norm(z["estimate"]),z["spread"],z["best"],z["rate"],1.-q[:,1]],1)
    assert a.shape[1]==len(CHANNELS)
    return a


def operator(name):
    return Reader(name)
