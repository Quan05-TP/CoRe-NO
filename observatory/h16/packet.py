"""Condition a resolvent on cross-station propagation evidence.

Fit an unlabeled atlas of joint signed responses. For every chart we
compute an interior map, a conditional station-deletion map and an
input-only score. A query can contradict the charts where they make
different, testable predictions. The interior forecast uses contrasts
in the induced maps across distance, delay and output scale.
"""
import math,numpy as np,torch
from torch import nn
from observatory.h15 import innovation,coherence,operator as op,orbit,retarded,laws
from observatory.h15.source import norm,rms
from . import modes

def lag_stat(p):
    # Same-site short/long changes and same-time spatial increments.
    dx=p[:,None]-p[None]
    dist=np.linalg.norm(dx[:,:,:2],axis=2)
    dt=abs(dx[:,:,2])
    valid=np.tril(np.ones_like(dist,dtype=bool),-1)
    masks=[(dist==0)&(dt==1),(dist==0)&(dt>=2),(dist>0)&(dist<3)&(dt==0),
           (dist>=3)&(dt==0),(dist>0)&(dist<3)&(dt==1),(dist>=3)&(dt==1)]
    L=[]
    for m in masks:
        h=np.argwhere(valid&m)
        if not len(h):raise ValueError("empty increment class")
        # Bounded number of rows, deterministic, independent of the data.
        if len(h)>40:h=h[np.linspace(0,len(h)-1,40,dtype=int)]
        a,b=h.T
        f=np.eye(len(p))[a]-np.eye(len(p))[b]
        L.append(f.T@f/len(f))
    return torch.tensor(np.stack(L),dtype=torch.float32)

def describe(z,L):
    m=z.size(1)
    a=(z@L.transpose(1,2).reshape(-1,m).T).view(len(z),len(L),m)
    e=(z[:,None]*a).sum(-1).clamp_min(1.e-5)
    return e.log()*.5

def clusters(data,plan):
    # The same number of draws per solver. No source tags in this feature
    # or in either learned inference map. Split recursively on exterior data.
    L=lag_stat(plan).to(data[0][0].device)
    xs=[]
    for x,y in data:
        n=min(len(x),65536)
        if n<32:raise ValueError("minimum solver support")
        ids=torch.linspace(0,len(x)-1,n,device=x.device).round().long()
        z,s=norm(x[ids])
        xs.append(torch.cat([z,(y[ids]/s).clamp(-7.,7.)],1))
    a=torch.cat(xs)
    f=describe(a[:,:75],L)
    trend=f[:,1]-f[:,0]
    local=f[:,2]-f[:,3]
    jump=f[:,4]-f[:,2]
    bins=[torch.arange(len(a),device=a.device)]
    for col in [f[:,0],trend,local,jump]:
        bins=[g for idx in bins for g in idx[torch.argsort(col[idx],stable=True)].chunk(2)]
    h=torch.stack([a[idx].double().T@a[idx].double()/len(idx)for idx in bins])
    return h*.96+h.mean(0,keepdim=True)*.04,L

def system(h,p):
    n=75
    bands=16
    Z=h[:,:n,:n]
    K=Z+.006*torch.eye(n,device=h.device)
    B=h[:,:n,n:]
    C=h[:,n:,n:]
    Q=torch.linalg.inv(K)
    s=Q.sum(2,keepdim=True)
    scale=s.sum(1,keepdim=True)
    P=Q-s@s.transpose(1,2)/scale
    weight=P@B
    logdet=torch.linalg.slogdet(K)[1]+scale.log().flatten()
    U=laws.dct().double().to(h.device)
    def variance(m):return (U.T@m@U).diagonal(dim1=1,dim2=2)
    uncertainty=variance(C-B.transpose(1,2)@weight).clamp_min(1.e-7)
    strength=variance(C).clamp_min(1.e-7)
    # Shared station masks for all times. No observation at a held site
    # is a regressor when checking that site.
    A=torch.as_tensor(op.stations(p),device=h.device,dtype=K.dtype)
    W=torch.linalg.solve(P*(A.T@A),P)
    denom=torch.sqrt(((W@K)*W).sum(-1).clamp_min(.001))
    W=W/denom[:,:,None]
    matrix=torch.cat([P,W.transpose(1,2),weight],2)
    centers=(Z.diagonal(dim1=1,dim2=2).mean(1))
    return dict(filters=matrix.transpose(1,2).flatten(0,1).T.float(),
        det=logdet.float(),conditional=uncertainty.sqrt().float(),
        total=strength.sqrt().float(),means=centers.float())

def prepare(data,p):
    fake=len(data)==1 and len(data[0][0])==75
    if fake:
        K=torch.eye(91,dtype=torch.double).repeat(16,1,1)
        L=lag_stat(p)
    else:K,L=clusters(data,p)
    out=system(K,p)
    sample=K.mean(0)
    q=sample[:75,:75]
    mixtures=retarded.decompose(p,sample)
    freq=mixtures@laws.dct().to(q.device)
    base=((freq.transpose(1,2)@q.float())*freq.transpose(1,2)).sum(-1)
    out.update(motion=L,delayed=mixtures.transpose(1,2).flatten(0,1).T,
               energy=base.clamp_min(.00016).rsqrt(),
               predict=modes.innovations(p,q).transpose(1,2).flatten(0,1).T)
    return {k:v.cpu() for k,v in out.items()}

class Packet(nn.Module):
    def __init__(self,plan,data,group,variant="Full",h=192,depth=4):
        super().__init__()
        self.variant=variant
        self.group=group
        M,out,sign=coherence.legs(plan,group)
        self.size=M.size(1)
        d=prepare(data,plan)
        op.register(self,dict(**d,basis=laws.dct(),rate=orbit.rates(plan),
             mask=M.abs().sum(-1),mat=M.flatten(0,1).T,index=out,
             inverse=out.argsort(1),sign=sign))
        self.weights=nn.Sequential(nn.Linear(6+16*4,112),nn.SiLU(),nn.Linear(112,16*3))
        self.weights[-1].bias.data.zero_()
        self.weights[-1].weight.data.mul_(.15)
        self.gain=nn.Linear(16*3+6+16,16)
        self.gain.bias.data.zero_()
        self.gain.weight.data.mul_(.1)
        self.stem=nn.Linear(4*self.size+12+16*6+54,h)
        self.layers=nn.ModuleList([coherence.Pool(h,True)for j in range(depth)])
        self.head=nn.Linear(h,32)
        self.head.bias.data.zero_()
        self.head.weight.data.mul_(.125)

    def estimate(self,z):
        n=len(z)
        p,r,a=(z@self.filters).view(n,16,-1).split((75,75,16),2)
        mag=(p*z[:,None]).sum(2).clamp_min(.0001)/74.
        e=-.5*(self.det+74*mag.log())
        e=(e-e.amax(1,keepdim=True)).clamp_min(-60.)
        h=(r.square().mean(2)+.001).log()
        score=-2.*(h-h.amin(1,keepdim=True))
        coarse=describe(z,self.motion)*.35
        if self.variant=="NoStation":score=score*0.
        if self.variant=="Flat":
            score=score*0.
            e=e*0.
        shared=torch.cat([coarse,.07*e,.28*score,.25*mag.log(),
                         .25*rms(a).squeeze(-1).log()],1)
        raw=self.weights(shared).view(n,3,16)
        if self.variant=="Flat":raw=raw*0.
        logits=.14*e+score
        prob=(raw+logits[:,None]).softmax(2)
        v=(prob[:,0,:,None]*a).sum(1)
        loo=(prob[:,1,:,None]*r).sum(1)
        # Posterior moment decomposition in the same output basis.
        amp=a@self.basis
        signal=v@self.basis
        spread=(prob[:,0,:,None]*(amp-signal[:,None]).square()).sum(1)
        inexplicable=(mag*prob[:,2])@self.conditional.square()
        noise=(spread+inexplicable+.0001).sqrt()
        strength=(mag*prob[:,2])@self.total.square()
        logsnr=.25*(signal.abs()+.001).log()-.25*noise.log()
        info=torch.cat([coarse,.26*score,.25*e,.25*mag.log()],1)
        balance=1.-noise.square()/(strength+.0001)
        adjust=(self.gain(torch.cat([logsnr,info],1))+.40*balance.clamp(-4.,1.)).sigmoid()
        if self.variant=="Open":adjust=adjust*0.+.5
        corrected=(signal*adjust)@self.basis.T
        return corrected,loo,info,prob,balance

    def components(self,z):
        n,g=len(z),self.group
        v,loo,info,w,balance=self.estimate(z)
        r=rms(z@self.rate)
        a=rms(z[:,:8]-z[:,8:16])
        u=(z@self.predict).view(n,4,75)
        sd=rms(u)
        low=torch.cat([r,a,sd.squeeze(-1)],1)
        stats=torch.cat([low,.25*low.log()],1)
        ext,past,future,all_other=(u/(sd+.05)).unbind(1)
        d=loo/(rms(loo)+.05)
        if self.variant=="NoStation":d=d*0.;ext=ext*0.
        odd=(past-future)*.7071
        even=(past+future+all_other)*.57735
        sig=torch.stack([z,odd+.44*d,even+.6*ext],1)
        panel=((sig@self.mat).view(n,3,g,self.size).transpose(1,2)).flatten(2)
        linear=(z@self.delayed).view(n,5,16)
        relative=(linear@self.basis)*self.energy
        if self.variant=="NoSplit":relative=relative*0.
        addition=(relative@self.basis.T)
        q=torch.cat([addition,(v/(rms(v)+.03))[:,None]],1)
        inv=self.inverse[None,:,None].expand(n,-1,6,-1)
        t=q[:,None].expand(n,g,-1,-1).gather(3,inv)*self.sign[None,:,None,None]
        h=self.stem(torch.cat((panel,self.mask.expand(n,-1,-1),t.flatten(2),
            stats[:,None].expand(-1,g,-1),info[:,None].expand(-1,g,-1)),2))
        for layer in self.layers:h=layer(h)
        delta,correction=self.head(h).chunk(2,-1)
        pow=(r+.002)[:,None].pow(.73)
        idx=self.index[None].expand(n,-1,-1)
        term=(delta@self.basis.T).gather(2,idx)*self.sign[None,:,None]*pow
        # A signed innovation can override the linear estimate in every band.
        df=(correction@self.basis.T).gather(2,idx)
        estimates=term+(1.+df.tanh())*v[:,None]
        return estimates.mean(1),estimates,torch.ones_like(estimates)/g
    def forward(self,z):return self.components(z)[0]
