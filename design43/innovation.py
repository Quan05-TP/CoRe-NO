"""Propagate only the surprise in a group of new reports.

At zero surprise the update to the hidden response and to both state
variables is exactly zero. The choice and four scalar reads use no hidden
values. An auxiliary exterior model, when present, runs on the same prefix.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import blocks as B, response as R, aperture as A


class Innovation(B.Block):
    def __init__(self,w=192,d=64,kind="Zero",depth=2,provider=None):
        super().__init__(w,d,kind,depth)
        self.provider=None if provider is None else provider.requires_grad_(False)
        self.square=nn.Linear(d,d,bias=False)
        self.rescale=nn.Linear(d,4)
        self.direction=nn.Linear(d,d,bias=False)
        self.memory=nn.Linear(d,d,bias=False)
        self.norm=nn.LayerNorm(d)
        self.step=nn.Parameter(torch.tensor(.4))
        self.extra=nn.Linear(d,2*d)
        self.data=nn.Linear(d,d,bias=False)
        self.explain=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,self.n))
        if kind=="Linear":self.extra.requires_grad_(False)

    def references(self,x):
        if self.provider is None:
            return x.index_select(1,self.enc.index)
        with torch.no_grad():
            p=self.provider(x)
            return p.ref+p.mean[:,:288]*p.scale

    def start(self,x):
        q,(a,r,den)=super().start(x)
        return q,(a,self.references(x),den)

    def readout(self,q,unit,ids,raw):
        mean,z,h=q
        a,r,den=unit
        j=self.loc[ids]
        b=torch.arange(len(mean),device=j.device)[:,None,None]
        x=(raw-r[b,j])/den[b,j]
        # Split amplitude from the orientation of a four-point contrast.
        norm=(.06+x.square().mean(2,keepdim=True)).sqrt()
        v=torch.cat([x/norm,x.clamp(-6.,6.)*.32],-1)
        p=self.read[ids]
        obs=(v.unsqueeze(-2)@p).squeeze(-2)
        basis=self.block(ids)
        first=h[:,None]+.50*basis
        r1,r2=self.contrast(obs).chunk(2,-1)
        interaction=obs.tanh()*z[:,None].tanh()
        direction=r1.tanh()*r2.tanh()
        even=self.square(interaction)+direction
        g=self.evolve(torch.cat([even,first],-1))
        if self.kind=="Linear":
            g=self.evolve(torch.cat([torch.zeros_like(even),first],-1))
        v1=self.flow(obs)*(g+.19)
        v2=self.merge(z[:,None])*self.direction(even)
        if self.kind=="Linear":v2=torch.zeros_like(v1)
        influence=v1+self.step*v2
        change=self.update(influence)
        strength=obs.square().mean(2,keepdim=True).clamp(0.,1.)
        # No update to any content state at x=0. Exclude the acquired
        # group in the feasible design even when its values are redundant.
        z1=z[:,None]+self.memory(influence)+obs*.42
        h1=h[:,None]+self.data(even)+strength*self.norm(g)
        return mean[:,None]+change,z1,h1

    def reward(self,q):
        return self.explain(q[2].detach())*.025

    def loss(self,all_x,picks):
        n=len(all_x)
        q,unit=self.start(all_x[:,:67])
        target=all_x[:,355:]/unit[0]
        # For every step compute the realized difference between two
        # response errors. Only the latter enters the update gradient.
        norm=(.12+target.square().mean(-1,keepdim=True)).sqrt()
        scale=.65+.35*norm
        def error(pred):
            return ((pred-target[:,None]).square().mean(2)+.004**2).sqrt()/scale
        initial=error(q[0][:,None])
        base=error(torch.zeros_like(q[0][:,None]))
        loss=initial.mean()
        ids=self.all_ids
        valid=torch.ones((n,self.n),device=target.device,dtype=torch.bool)
        raw=all_x[:,67:355][:,self.loc]
        for stage in range(2):
            next_q=self.readout(q,unit,ids,raw)
            after=error(next_q[0])
            before=error(q[0][:,None])
            gain=(before-after).detach()
            score=self.reward(q)
            # Favor high predicted value under a soft exploratory policy.
            prob=(score.detach().masked_fill(~valid,-torch.inf)*150.).softmax(1)
            wt=.45*valid/valid.sum(1,keepdim=True)+.55*prob
            avg=lambda z:(wt*z).sum(1,keepdim=True)
            clip=lambda z:z.clamp(-.16,.16)
            center=lambda z:z-avg(z)
            p=F.smooth_l1_loss(score,clip(gain),beta=.035,reduction="none")
            c=F.smooth_l1_loss(center(score),clip(center(gain)),beta=.035,reduction="none")
            loss=loss+1.35*avg(after).mean()+2.5*avg(p+c).mean()
            # One prefix estimate and the probability of a >67 win after
            # each acquired group. Train on a random and a selected subset.
            row=torch.arange(n,device=target.device)
            r=torch.rand_like(score).masked_fill(~valid,-1.)
            first=r.argmax(1)
            if not stage:first[:n//5]=0
            first[n//2:]=prob[n//2:].argmax(1)
            truth=torch.cat([(before<base).float(),(before<initial).float()],1)
            loss=loss+.03*F.binary_cross_entropy_with_logits(self.risk(q),truth)
            valid=self.valid[first]
            q=tuple(y[row,first]for y in next_q)
        final=error(q[0][:,None])
        truth=torch.cat([(final<base).float(),(final<initial).float()],1)
        return loss+.025*F.binary_cross_entropy_with_logits(self.risk(q),truth)


def run(base,name,steps=5120,batch=128,lr=.0013,device="cuda",seed=43537,extra=False,**kw):
    from . import pilot as J,waves as W,feedback as G,substitute as U
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    net=Innovation(**kw).to(device)
    if extra:
        p=R.Effect()
        p.load_state_dict(torch.load(base/"pilotA.pt",weights_only=True,map_location="cpu"))
        net.provider=p.eval().requires_grad_(False).to(device)
    train=torch.tensor(np.concatenate([W.load(base/"physics",0)[0],G.load(base)]),device=device)
    x,m=W.load(base/"physics",1)
    print(net.n,net.loc.unique().numel(),sum(p.numel()for p in net.parameters()),flush=True)
    def screen(a,k):
        modes=("Block","Original","Uniform","Open")if k<steps else ("Block","Original","Uniform","Open","Inner","Spread")
        B.evaluate(a,x,m,modes)
    J.fit(net,train,steps=steps,batch=batch,lr=lr,every=1024,callback=screen,save=base/(name+".pt"))
    U.compare(net,x,m,net.provider)
