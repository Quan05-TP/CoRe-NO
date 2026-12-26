"""Two selections of four exterior sites, compared with fixed designs."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from . import laboratory as L, aperture as A, response as R, transport as T


def layouts():
    inst=L.instrument()
    cand={tuple(p[:2]):i for i,p in enumerate(inst.pos)}
    packs=[list(range(4)),list(range(4,8))]
    # Include both opposite-edge pairs, one-sided, radial and tangential stencils.
    for name in ("Inner","Spread"):
        ids=inst.spatial(name)
        packs.extend([ids[:4],ids[4:]])
    for r in (4,15):
        for j in (3,7,11,15):
            h=1 if r==15 else -1
            for group in ([(r+t*h,j)for t in range(4)],[(r,j+t)for t in range(-1,3)],
                          [(r+t*h,j+s)for t in (0,1)for s in (0,1)]):
                for reverse in (False,True):
                    sites=[p[::-1]if reverse else p for p in group]
                    if all(p in cand for p in sites):packs.append([cand[p]for p in sites])
    for j in (2,5,7,8,9,10,11,12,14,17):
        for r in (4,3,2):
            group=[(r,j),(19-r,j),(j,r),(j,19-r)]
            if len(set(group))==4 and all(p in cand for p in group):packs.append([cand[p]for p in group])
    done=set()
    p=[]
    for ids in packs:
        if tuple(sorted(ids))not in done:
            p.append(ids)
            done.add(tuple(sorted(ids)))
    p=np.asarray(p)
    assert np.array_equal(p[:2].reshape(-1),np.arange(8))
    assert np.array_equal(p[2:4].reshape(-1),inst.spatial("Inner"))
    assert np.array_equal(p[4:6].reshape(-1),inst.spatial("Spread"))
    valid=~(p[:,None,None,:]==p[None,:,:,None]).any((2,3))
    assert valid.any(-1).all()
    return p,valid


class Block(nn.Module):
    def __init__(self,w=192,d=64,kind="Block",depth=2):
        super().__init__()
        self.kind=kind
        self.enc=A.Encode()
        self.w,self.d=w,d
        p,valid=layouts()
        self.n=len(p)
        self.register_buffer("loc",torch.as_tensor(p,dtype=torch.long))
        self.register_buffer("valid",torch.as_tensor(valid))
        self.register_buffer("cost",torch.as_tensor((p>=8).sum(1),dtype=torch.long))
        self.level=nn.Linear(self.enc.signed,3*w,bias=False)
        self.input=nn.Linear(self.enc.even,w)
        self.shared=nn.Sequential(*(R.Unit(w)for _ in range(depth)),nn.LayerNorm(w))
        self.gate=nn.Linear(w,w)
        self.direct=nn.Linear(w,16,bias=False)
        self.state=nn.Linear(w,d,bias=False)
        self.even=nn.Linear(w,d)
        self.block=nn.Embedding(self.n,d)
        self.read=nn.Parameter(torch.randn(self.n,8,d)*.35)
        self.contrast=nn.Linear(d,2*d,bias=False)
        self.evolve=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,d))
        self.flow=nn.Linear(d,d,bias=False)
        self.update=nn.Linear(d,16,bias=False)
        self.merge=nn.Linear(d,d,bias=False)
        self.layer=nn.LayerNorm(d)
        self.value=nn.Sequential(nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,self.n))
        self.convex=nn.Linear(d,1)
        self.precision=nn.Linear(d,2)
        self.register_buffer("all_ids",torch.arange(self.n)[None])

    def start(self,x):
        s,t,a,r,den=self.enc(x)
        z,f,g=self.level(s).chunk(3,-1)
        h=self.shared(self.input(t)+1.8*(f.tanh()*g.tanh()))
        init=z*(self.gate(h)+.45)
        mean=self.direct(init)*.5
        return (mean,self.state(init),self.even(h)),(a,r,den)

    def readout(self,q,unit,ids,raw):
        # Shape [examples,groups,4]. Compute only the provided groups.
        a,r,den=unit
        j=self.loc[ids]
        b=torch.arange(len(q[0]),device=j.device)[:,None,None]
        x=(raw-r[b,j])/den[b,j]
        norm=(1.+x.square().mean(2,keepdim=True)).sqrt()
        v=torch.cat([x/norm,x.clamp(-6.,6.)*.38],-1)
        p=self.read[ids]
        inno=(v.unsqueeze(-2)@p).squeeze(-2)
        mean,z,h=q
        signal=inno+z[:,None]
        l,u=self.contrast(signal).chunk(2,-1)
        pair=l.tanh()*u.tanh()
        basis=self.block(ids)
        update=self.evolve(torch.cat([pair+inno.tanh()*z[:,None].tanh(),h[:,None]+.5*basis],-1))
        influence=self.flow(inno)+self.merge(z[:,None])
        diff=self.update((update+.12)*influence)
        out=mean[:,None]+diff
        return out,signal,self.layer(h[:,None]+pair+update+.28*basis)

    def reward(self,q):
        return self.value(q[2].detach())

    def risk(self,q):
        return self.precision(q[2].detach())

    def loss(self,all_x,picks):
        n=len(all_x)
        q,unit=self.start(all_x[:,:67])
        target=all_x[:,355:]/unit[0]
        norm=(.25+target.square().mean(-1,keepdim=True)).sqrt()
        scale=.6+.4*norm
        def error(pred):
            return ((pred-target[:,None]).square().mean(2)+.003**2).sqrt()/scale
        initial=error(q[0][:,None])
        loss=initial.mean()
        ids=self.all_ids
        valid=torch.ones((n,self.n),device=target.device,dtype=torch.bool)
        raw=all_x[:,67:355][:,self.loc]
        for stage in range(2):
            q1=self.readout(q,unit,ids,raw)
            after=error(q1[0])
            before=error(q[0][:,None])
            gain=(before-after).detach()
            val=self.reward(q)
            # Weight both arms of each contrast. An arbitrarily bad earlier
            # estimate cannot improve the response objective.
            policy=(val.detach().masked_fill(~valid,-torch.inf)*35.).softmax(1)
            wt=.6*valid/valid.sum(1,keepdim=True)+.4*policy
            obs=(wt*after).sum(1)
            value=(wt*F.smooth_l1_loss(val,gain,beta=.05,reduction="none")).sum(1)
            # Relative within-window changes also have a centered target.
            center=lambda z:z-(wt*z).sum(1,keepdim=True)
            contrast=(wt*F.smooth_l1_loss(center(val),center(gain),beta=.05,reduction="none")).sum(1)
            loss=loss+obs.mean()+2.*(value+contrast).mean()
            truth=torch.cat([(before<error(torch.zeros_like(q[0][:,None]))).float(),
                             (before<initial).float()],1)
            loss=loss+.025*F.binary_cross_entropy_with_logits(self.risk(q),truth)
            if stage==0:
                u=torch.rand(n,self.n,device=target.device)
                first=u.argmax(1)
                first[:n//5]=0
                first[n//2:]=val.detach()[n//2:].argmax(1)
                valid=self.valid[first]
                row=torch.arange(n,device=first.device)
                q=tuple(y[row,first]for y in q1)
        return loss


@torch.no_grad()
def observe(net,x,ask,mode="Block",forced=None,cap=8):
    q,unit=net.start(x)
    n=len(x)
    feasible=net.valid&(net.cost[:,None]+net.cost[None]<=cap)
    allowed=feasible.any(1).expand(n,-1)
    row=torch.arange(n,device=x.device)
    init=net.reward(q)
    value=[]
    groups=[]
    forecasts=[]
    probabilities=[]
    for stage in range(3):
        forecasts.append(q[0]*unit[0])
        probabilities.append(net.risk(q).sigmoid())
        if stage==2:break
        score=net.reward(q)
        if mode=="Open":score=init
        if forced is not None:j=forced[:,stage]
        else:j=score.masked_fill(~allowed,-torch.inf).argmax(1)
        value.append(score[row,j])
        groups.append(j)
        raw=torch.cat([ask(i)for i in net.loc[j].unbind(1)],1)[:,None,:]
        q=tuple(t[:,0]for t in net.readout(q,unit,j[:,None],raw))
        if stage==0:allowed=feasible[j]
    return torch.stack(forecasts,1),torch.stack(groups,1),torch.stack(value,1),torch.stack(probabilities,1)


def draw(n,network,seed=4391):
    rng=np.random.default_rng(seed)
    valid=network.valid.cpu().numpy()
    first=rng.integers(len(valid),size=n)
    other=np.where(valid[first],rng.random((n,len(valid))),-1.).argmax(1)
    return np.stack([first,other],1)


@torch.no_grad()
def evaluate(net,x,meta,modes,batch=128):
    from . import pilot as J
    net.eval()
    device=net.loc.device
    for name in modes:
        preds,groups=[],[]
        p=None
        if name in ("Original","Inner","Spread"):
            j=("Original","Inner","Spread").index(name)*2
            p=np.tile(np.array([j,j+1]),(len(x),1))
        if name=="Uniform":p=draw(len(x),net)
        for k in range(0,len(x),batch):
            a=torch.as_tensor(x[k:k+batch,:355],device=device)
            forced=None if p is None else torch.as_tensor(p[k:k+batch],dtype=torch.long,device=device)
            w=T.Queries(a[:,67:])
            y,g,_,_=observe(net,a[:,:67],w.ask,name,forced)
            w.design()
            preds.append(y.cpu().numpy())
            groups.append(g.cpu().numpy())
        f=np.concatenate(preds)
        g=np.concatenate(groups)
        if name==modes[0]:print("Prefix",J.summary(x[:,355:],f[:,0],meta).round(5),flush=True)
        print(name,J.summary(x[:,355:],f[:,-1],meta).round(5),len(np.unique(g,axis=0)),flush=True)
    net.train()


def run(base,name,steps=4096,batch=96,lr=.0013,device="cuda",seed=43537,**kw):
    from . import pilot as J,waves as W,feedback as G
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    net=Block(**kw).to(device)
    train=torch.tensor(np.concatenate([W.load(base/"physics",0)[0],G.load(base)]),device=device)
    x,m=W.load(base/"physics",1)
    print(net.n,net.loc.unique().numel(),sum(p.numel()for p in net.parameters()),flush=True)
    def screen(a,k):
        modes=("Block","Original","Uniform","Open")if k<steps else ("Block","Original","Uniform","Open","Inner","Spread")
        evaluate(a,x,m,modes)
    return J.fit(net,train,steps=steps,batch=batch,lr=lr,every=1024,callback=screen,save=base/(name+".pt"))
