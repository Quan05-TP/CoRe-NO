"""Conditional risk differences for a two-stage experiment.

In each training minibatch the first quarter provides four outcomes
for the same simulated trajectories. This gives paired policy targets.
At inference one forward pass of the expensive response operator is
required, after acquiring two groups of four scalar reports.
"""
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from . import designs as D,channel as H,aperture as A,pilot as J,transport as T


def accuracy(err,p,y,unit):
    # Risk prediction is distinct from the gain from a new instrument.
    n=A.rms(y)
    zero=n/(.65*unit+.35*(n.square()+.12*unit.square()).sqrt())
    win=(A.rms(y-p)<n).float()
    return torch.cat([win,(zero-err).clamp(-2.,2.)],1)


class Policy(nn.Module):
    def __init__(self,features,even,d=112):
        super().__init__()
        self.probe=nn.Linear(features,2*d,bias=False)
        self.abs=nn.Linear(even,d)
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,5))
        self.update=nn.Sequential(nn.Linear(d+17,d),nn.SiLU(),nn.Linear(d,1))

    def forward(self,encoded):
        s,f,amp,r,den=encoded
        a,b=self.probe(s).chunk(2,-1)
        h=self.abs(f)+1.6*a.tanh()*b.tanh()
        return h,.05*self.head(h)

    def next(self,h,x,a,v,encoded):
        e=x-x.mean(1,keepdim=True)
        lev=A.rms(e)
        z=(v-x[:,:1])/lev
        q=(v-x.mean(1,keepdim=True))/lev
        # Secondary evidence is a local contrast, not a raw voltage.
        dy=v-v.mean(1,keepdim=True)
        g=dy/(.03*lev+A.rms(dy))
        c=torch.cat([q.abs(),q*g,g.abs(),z*q,a[:,None].float()],1)
        return self.update(torch.cat([h,c],1))*.05


class Choice(nn.Module):
    def __init__(self,train=None,key="Choice",width=288,rank=320,paired=4,fixed=None):
        super().__init__()
        self.sensor=D.Sensor()
        self.kind=key
        self.fixed=fixed
        self.paired=paired
        self.channel=H.Channel(train,width,rank,key)
        enc=self.sensor.enc
        self.policy=Policy(enc.signed,enc.even)
        self.risk=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,2))

    def decide(self,x):
        return self.policy(self.sensor.enc(x))[1]

    def second(self,x,a,first):
        u=self.sensor.enc(x)
        h,_=self.policy(u)
        return self.policy.next(h,x,a,first,u)

    def estimate(self,x,raw,j):
        data,extra=self.sensor.complete(x,raw,j)
        y,q,h=self.channel(data,extra,D.frames(j))
        return y,q,self.risk(h.detach())

    def counterfactuals(self,x):
        n=len(x)
        m=n//self.paired
        b=torch.arange(n,device=x.device)
        # A small set of complete pairs. All remaining windows use
        # one randomized path. Each source example is seen once.
        all_reports=self.sensor.reports(x)
        arms=self.sensor.arms
        a=arms.expand(m,4).flatten()
        ix=torch.cat([b[:m,None].expand(-1,4).flatten(),b[m:]])
        j=torch.cat([a,torch.randint(0,4,(n-m,),device=x.device)])
        if self.key_fixed():j=j*0+self.fixed
        raw=all_reports[ix,j]
        return m,ix,j,raw

    def key_fixed(self):
        return self.fixed is not None

    def loss(self,x,picks):
        m,ix,j,v=self.counterfactuals(x)
        cond=x[:,:67]
        y=x[:,355:].index_select(0,ix)
        u=self.sensor.enc(cond)
        unit=u[2].index_select(0,ix)
        p,parts,r=self.estimate(cond.index_select(0,ix),v,j)
        err=D.end_error(p,y,unit)
        target=accuracy(err.detach(),p.detach(),y,unit)
        prob=F.binary_cross_entropy_with_logits(r[:,:1],target[:,:1])
        cal=F.smooth_l1_loss(r[:,1:],target[:,1:],beta=.10)
        # Reweight repetitions, so no row is exposed more to a direct
        # loss just because we have all four designs for it.
        def avg(t):
            return (.25*t[:4*m].sum()+t[4*m:].sum())/len(x)
        per_view=D.end_error(parts,y[:,None],unit[:,None]).mean(1)
        assert per_view.shape==err.shape==(len(ix),1)
        base=avg(err+.067*per_view)
        h,f=self.policy(u)
        first=j[:4*m]//2
        value=self.policy.next(h[:m,None].expand(-1,4,-1).flatten(0,1),
                               cond.index_select(0,ix[:4*m]),first,v[:4*m,:4],None)
        g=value.reshape(m,2,2)[:,:,0]
        actual=err[:4*m].detach().reshape(m,4)
        branch=actual.view(m,2,2)
        # Train first action on the realized outcome had the present
        # second action been used after each possible first report.
        selected=branch.gather(2,(g.detach()<0.).long()[...,None]).squeeze(2)
        diff=selected[:,0]-selected[:,1]
        rel=actual-actual.mean(1,keepdim=True)
        loss=lambda a,b:F.smooth_l1_loss(a,b.clamp(-.42,.42),beta=.07)
        rank=loss(f[:m,0],diff)+loss(f[:m,1:],rel)+loss(g,branch[...,1]-branch[...,0])
        if self.key_fixed():rank=0.*rank
        return base+.024*(prob+cal)+.83*rank

    @torch.no_grad()
    def validate(self,x,m):
        self.eval()
        for mode in (("Learned","Static","Open","Cap",0,1,2,3)if not self.key_fixed()else (self.fixed,)):
            out=[]
            choices=[]
            for b in range(0,len(x),512):
                a=torch.as_tensor(x[b:b+512,:355],device=self.sensor.plan.device)
                forced=None
                if isinstance(mode,int):forced=torch.full((len(a),),mode,device=a.device,dtype=torch.long)
                w=T.Queries(a[:,67:])
                j,v,_,_=D.access(self,a[:,:67],w.ask,mode,forced)
                assert torch.equal(w.design(),self.sensor.plan[j])
                if mode=="Cap":assert (j!=3).all()
                y,_,risk=self.estimate(a[:,:67],v,j)
                assert torch.isfinite(y).all()
                out.append(y.cpu().numpy())
                choices.append(j.cpu().numpy())
            ids=np.concatenate(choices)
            hist=[np.bincount(ids[m[:,0]==k],minlength=4).tolist()for k in (0,1)]
            print(self.kind,mode,J.summary(x[:,355:],np.concatenate(out),m).round(6),hist,flush=True)
        self.train()
