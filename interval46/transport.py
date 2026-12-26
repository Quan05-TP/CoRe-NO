"""Shared conditional change model with held-site residual transport."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import baseline as B,laws,geometry as G


class Library(nn.Module):
    def __init__(self,layout):
        super().__init__()
        p,det,gain,var,loo,sigma,labels,w,ok,dist=laws.prepare(layout)
        a,b=np.triu_indices(75)
        def keep(k,x):
            self.register_buffer(k,torch.as_tensor(np.ascontiguousarray(x)),persistent=False)
        keep("a",a.astype(np.int64))
        keep("b",b.astype(np.int64))
        keep("p",(p[:,a,b].T*(1.+(a!=b)[:,None])).astype("f"))
        keep("gain",gain.reshape(-1,75).T)
        keep("var",var.reshape(-1,3,16).mean(-1))
        keep("loo",loo.reshape(-1,75).T)
        keep("sigma",sigma)
        keep("det",det)
        keep("labels",labels)
        keep("prior",np.log(labels@labels.sum(0)))
        keep("transfer",w)
        keep("exact",ok)
        keep("quality",np.exp(-.35*dist))

    def evaluate(self,b,ablate=False):
        # All sufficient statistics are rowwise. Centering removes an
        # unknown offset. No data from a different episode enter.
        x=b[:,:3].flatten(1)
        unit=x.square().mean(1,True).clamp_min(1.e-7).sqrt()
        x=x/unit
        d=b[:,3:]
        recent=d[:,1]
        level=(b[:,2]-b[:,1]).square().mean(1,True)
        older=(b[:,1]-b[:,0]).square().mean(1,True)
        amp=(.5*(level+older)+.000004).sqrt()/unit
        tri=x.index_select(1,self.a)*x.index_select(1,self.b)
        energy=(tri@self.p/74.).clamp_min(.00001)
        evidence=(-.5/74.)*self.det-.5*energy.log()
        future=(x@self.gain).reshape(len(b),-1,3,16)/amp[:,:,None,None]
        loo=(x@self.loo).reshape(len(b),-1,25)/amp[:,:,None]
        pred=loo.clip(-7.,7.)
        error=(pred-recent[:,None]).square()
        err2=error.mean(2)
        risk=(energy/amp.square())[:,:,None]*self.var
        scale=(energy/amp.square())[:,:,None]*self.sigma+.0225
        probe=-.5*(scale.log()+(error/scale).clamp_max(25.)).mean(2)
        # Do not count 25 overlapping deletion tests as independent data.
        score=21.*evidence-self.prior
        score0=score
        if not ablate:score=score+2.5*probe
        raw=score0.softmax(1)
        prob=score.softmax(1)
        global_y=torch.einsum("bk,bkij->bij",prob,future)
        untested=torch.einsum("bk,bkij->bij",raw,future)
        # Family summaries use a within-family Gibbs law. Keep these
        # distinct from joint mass, including for unlikely families.
        mat=score[:,:,None].masked_fill(self.labels[None]==0,-1.e6)
        w=mat.softmax(1)
        mass=prob@self.labels
        response=(w.transpose(1,2)@future.flatten(2)).reshape(len(b),8,3,16).transpose(1,2)
        residual=(recent-(prob[:,None]@pred).squeeze(1))
        loo_err=w.transpose(1,2)@error
        rms=loo_err.mean(-1).add(.0001).sqrt()
        risks=w.transpose(1,2)@risk
        spread=(w.transpose(1,2)@future.square().mean(-1)).transpose(1,2)-response.square().mean(3)
        sigma=risks.transpose(1,2)+spread.clamp_min(0.)
        between=(prob[:,None]@future.square().mean(-1)).squeeze(1)-global_y.square().mean(2)
        noise=(prob[:,None]@risk).squeeze(1)+between.clamp_min(0.)
        # Shrink the posterior toward the zero change when predictions
        # disagree. Relative reference is the error of zero change.
        strength=global_y.square().mean(-1)
        power=strength/(strength+noise+.0001)
        causal=power.sqrt().unsqueeze(2)*global_y
        features=torch.cat([mass,rms.log(),(w.transpose(1,2)@probe[:,:,None]).squeeze(2),
                 torch.log1p(noise),power,(residual*recent).mean(1,True),
                 (d[:,0]*d[:,1]).mean(1,True),(level+.000001).log(),
                 (older+.000001).log(),amp.log()],1)
        if ablate:
            # This control must also remove every learned probe path.
            features=torch.cat([features[:,:8],features[:,8:24]*0.,features[:,24:30],
                                features[:,30:31]*0.,features[:,31:]],1)
            residual=residual*0.
        return response,sigma,global_y,untested,causal,features,residual,power,prob

    def witness(self,b,residual,exact_only=False):
        # u-v=q-p. Estimate signed cross-products of an unobserved
        # correction at q and report p by moving both to the outside.
        # At delay one there is only a past-to-present analogue.
        # With two past changes there is no two-delay analogue.
        d=b[:,3:]
        a=residual[:,None,:,None]*d[:,:,None,:]
        k=(a.flatten(2)@self.transfer).reshape(-1,2,16,25)
        quality=self.exact if exact_only else self.quality
        k=k*quality
        e=(k*d[:,1,None,None,:]).sum(-1)/25.
        # Same-delay estimate pairs the last response with last reports.
        return torch.stack([e[:,1],e[:,0],e[:,1]*0.],1)


NAMES=("Witness","NoWitness","NoProbe","NoGuard","DirectMix")
EXTRA=("Marginal","Deleted","Conservative","Exact","Reverse","Open","Guarded")
PRIMARY="Witness"


class Reader(B.Objective):
    def __init__(self,layout,kind):
        super().__init__()
        self.kind=kind
        assert kind in NAMES
        self.library=Library(layout)
        self.logits=B.block(35+3*10*10+24,256,3*12)
        self.risk=B.block(35+3*10*10+24,192,3*3)
        self.head=B.block(125,256,48)if kind=="DirectMix"else None
        self.register_buffer("bias",torch.tensor([0.,0.,0.,0.,0.,0.,0.,0.,1.,-.5,0.,0.]))
        self.mode="Main"

    def dispatch(self,x):
        b,s=B.normalize(x)
        h=self.library
        r,var,post,raw,safe,feat,eps,conf,prob=h.evaluate(b,self.kind=="NoProbe")
        ex=h.witness(b,eps,self.mode=="Exact")
        if self.kind=="NoWitness"or self.mode=="Open":ex=ex*0.
        if self.mode=="Reverse":ex=-ex
        if self.head is not None:ex=self.head(b.flatten(1)).reshape(-1,3,16)
        actions=torch.cat([r,post[:,:,None],ex[:,:,None]],2)
        gram=(actions.detach()@actions.detach().transpose(2,3))/16.
        inp=torch.cat([feat,gram.flatten(1).asinh(),torch.log1p(var).flatten(1)],1)
        logits=self.logits(inp).reshape(-1,3,12)+self.bias
        weights=logits[:,:,:9].softmax(-1)
        pred=(weights[:,:,:,None]*actions[:,:,:9]).sum(2)
        res=ex*logits[:,:,9:10].tanh()
        magnitude=1.3*torch.sigmoid(logits[:,:,10:11]+1.)
        effect=(pred+res)*magnitude
        crit=self.risk(inp).reshape(-1,3,3)
        odds=crit[:,:,0]
        # Predict the increase in skill, the regret of an incorrect
        # action, and the event that the action beats persistence.
        scale=crit[:,:,1]
        bound=F.softplus(crit[:,:,2])
        learn=torch.sigmoid(logits[:,:,11]+1.)
        guard=(conf/(conf+.065)).sqrt()
        if self.kind=="NoGuard":guard=guard*0.+1.
        proposal=effect*(learn*guard)[:,:,None]
        lookup={"Marginal":raw,"Deleted":post,"Conservative":safe,
                "Guarded":proposal*(scale>bound*.25)[:,:,None]}
        value=lookup.get(self.mode,proposal)
        return value,s,odds,scale,bound,conf

    def estimate(self,x):return self.dispatch(x)[:2]

    def loss(self,v,_):
        p,s,q,g,r,c=self.dispatch(v[:,:75])
        y=v[:,75:].reshape(-1,3,16)/s
        e=((p-y).square().mean(2)+1.e-5).sqrt()
        h=(y.square().mean(2)+1.e-5).sqrt()
        skill=(h-e.detach())/(h+e.detach())
        event=(e.detach()<h).float()
        bce=F.binary_cross_entropy_with_logits(q,event)
        return e.mean()+.055*bce+.22*F.smooth_l1_loss(g,skill)+.18*F.smooth_l1_loss(r,F.relu(-skill))
