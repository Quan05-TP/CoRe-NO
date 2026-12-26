"""A conditional reader over propagation laws with nuisance backgrounds.

The experiment can change time scale, mean flow or the energy of an
unknown static field without disclosing it. For each trial, test
whether observed spatial smoothness belongs to the changing part.
"""
import numpy as np
import torch
from torch import nn
from design43 import aperture as A,designs as F,continuum as U
from alias44 import operator_bank as B,dispersion as D,transport as T
from . import dual as L


def moving(xyz,which):
    # A velocity may point in any of eight directions.
    drift,dt=T.dictionary(xyz)
    u=np.arange(len(dt))
    v=((u%37)//8)
    keep=(dt[:,0]==1)&(v>=1)&(v<=3)&((u//37)%2==1)
    a=dt[keep].copy()
    a[:,0]=3
    wave,tags=D.dictionary(xyz)
    z=(tags[:,0]==1)&(tags[:,3]==1.)
    null=(tags[:,0]==0)
    slow=(tags[:,0]==2)&(tags[:,2]!=.009)
    return np.concatenate((wave[null|slow|z],drift[keep])),np.r_[tags[null|slow|z],a]


def families(xyz,which="full"):
    # Many sensor values in a frame can come from one latent
    # static background. It contributes to the likelihood but
    # cancels in the requested difference. All physical predictions
    # use the same frequency and velocity hypotheses for all systems.
    val,tags=moving(xyz,which)
    pos=xyz[:,:2].astype(float)-9.5
    d2=((pos[:,None]-pos[None])**2).sum(-1)
    scene=.42*np.exp(-d2/6.)+.39*np.exp(-d2/42.)+.19*(pos@pos.T/28.)
    # Spatial correlations and a persistent slope, sampled once.
    mats=[]
    desc=[]
    for power in ((0.,) if which=="noScene" else (0.,5.,100.)):
        # The measurement variance below is relative to dynamic power.
        m=tags.copy()
        v=val+power*scene[None]
        if power:
            allow=(m[:,0]!=1)|((m[:,1]<2.)&(m[:,2]<2.1))
            m,v=m[allow].copy(),v[allow]
            m[:,0]+=4
        mats.append(v)
        desc.append(m)
    return np.concatenate(mats),np.concatenate(desc)


def factors(xyz,which):
    q,m,h,g=B.C.factors(xyz,which,noise=(.024,.22),builder=families,variance=True)
    a,b=np.triu_indices(74)
    tri=(g[:,a,b]*(1.+(a!=b))).T
    # Keep wave, sweep, correlated and independent laws, allowing
    # exchangeable directions from either background class.
    key=m[:,0].astype(int)
    ids=(key%4)+4*(key>=4)
    k=4 if which=="noScene"else 8
    labels=np.eye(k)[ids]
    assert labels.sum(0).min()>0
    # Remove within-family log multiplicity before comparison.
    mean=m[:,2].copy()
    j=key%4==3
    mean[j]=np.hypot(mean[j],m[j,3])
    lo=np.stack([m[:,1],mean,m[:,4],m[:,6],m[:,7]],1)
    return q,a,b,tri,h.transpose(2,0,1).reshape(74,-1),m[:,5],labels,lo


class Posterior(L.Image):
    def __init__(self,which):
        nn.Module.__init__(self)
        with B.limited():
            cols=list(zip(*(factors(x,which) for x in B.geometry())))
        for i,(k,c) in enumerate(zip(("q","a","b","p","h","det","labels","bands"),cols)):
            v=np.stack(c)
            if i in (0,1,2,6):
                assert all(np.array_equal(x,c[0])for x in c)
                v=v[0]
            self.register_buffer(k,torch.as_tensor(np.ascontiguousarray(v),
                    dtype=torch.long if i in (1,2) else torch.float32),persistent=False)


def changes():
    _,p,_,_=A.layout()
    ix={tuple(a):i for i,a in enumerate(p)}
    idx=[[ix[u,v,t]for u,v,k in p if k==-3]for t in (-3,-2,-1)]
    # Rows with an exact predecessor. Every new decision is a
    # function only of measurements already received.
    nxt=[[ix[u,v,t]for u,v,k in p if k==0]for t in (-1,0)]
    return torch.tensor(np.concatenate([np.ravel(idx),np.ravel(nxt)]),dtype=torch.long)


def evidence(x,lag):
    a,b,c,m,n=x.index_select(1,lag).split([16,16,16,12,12],1)
    d=b-a
    e=c-b
    f=n-m
    S=A.rms
    scale=S(x-x.mean(1,True))
    rate=S(torch.cat([d,e,f],1))+.0005*scale
    def pair(p,q):
        return (p*q).mean(1,True)/(S(p)*S(q)+1.e-33)
    def center(u):
        return u-u.mean(1,True)
    def sensor(u):
        return (u[:,::2]-u[:,1::2])
    level=torch.cat([torch.log((S(r)/scale).clamp(.00001,100.))for r in
                     (d,e,f,d-e,d+e,center(d),center(e),sensor(d),sensor(e),sensor(c))],1)
    signal=torch.cat([pair(u,v) for u,v in ((d,e),(sensor(d),sensor(e)),
        (center(d),center(e)),(center(a),center(c)),(d,center(b)),(e,center(b)))],1)
    return torch.cat([level,signal],1),rate


class Reader(U.Reader):
    def __init__(self,bank,key="Evolve"):
        super().__init__(bank,"NoLong")
        self.kind=key
        self.rule="Learned"
        self.learn=.80
        self.paired=8
        if key=="SparsePair":self.paired=16
        if key=="UniformFit":self.learn=0.
        self.image=Posterior("noScene" if key=="NoScene" else "full")
        k=self.image.labels.shape[-1]
        self.register_buffer("lag",changes())
        self.register_buffer("bias",torch.tensor([-1.5]*k+[2.]))
        self.register_buffer("wave",torch.tensor([(i%4==1)for i in range(k)]+[False]))
        self.register_buffer("scene",torch.tensor([(i>=4)for i in range(k)]+[False]))
        self.register_buffer("null",torch.tensor([(i%4==0)for i in range(k)]+[False]))
        self.register_buffer("flow",torch.tensor([(i%4 in (2,3))for i in range(k)]+[False]))
        nin=288+5*k+(k+1)**2+16
        self.mixer=nn.Sequential(nn.Linear(nin,176),nn.SiLU(),nn.Linear(176,96),
                                 nn.SiLU(),nn.Linear(96,k+1))
        self.risk=nn.Sequential(nn.Linear(nin,144),nn.SiLU(),nn.Linear(144,2))

    def components(self,x,raw,j):
        data,extra=self.sensor.complete(x,raw,j)
        y,views,h=self.channel(data,extra,F.frames(j))
        u=torch.cat([x,raw],1)
        cand,desc=self.image(u,j)
        signal,time=evidence(x,self.lag)
        rates=torch.cat([cand,y[:,None]],1)
        z=(rates.detach()/time[:,None]).clamp(-1.e6,1.e6)
        gram=(z@z.transpose(1,2)/16.).flatten(1).asinh()
        if self.kind=="NoSignal":signal=signal*0.
        if self.kind=="NoEvidence":desc=desc*0.
        if self.kind=="NoLatent":h=h*0.
        if self.kind=="NoGram":gram=gram*0.
        inp=torch.cat([h.detach(),desc,gram,signal],1)
        logits=self.mixer(inp)+self.bias
        odds=desc[:,:cand.shape[1]]/.15
        # A fixed-rank, exterior-only summary of class support.
        log_e=odds.logsumexp(1,True)
        prob=(odds-log_e).exp()
        return rates,views,self.risk(inp),logits,prob

    def estimate(self,x,raw,j):
        rates,views,r,logits,prob=self.components(x,raw,j)
        mode=self.rule
        if self.kind=="Credible"or mode=="Weight":
            # Use external evidence to tilt the prior, including
            # the probability of a static background.
            logits=logits+torch.cat([.38*prob.clamp_min(1.e-10).log()+.75,prob[:,:1]*0.],1)
        if self.kind=="NoNull"or mode=="NoNull":logits=logits.masked_fill(self.null,-100.)
        for k,v in (("NoWave",self.wave),("NoDrift",self.flow),("Clean",self.scene)):
            if mode==k:logits=logits.masked_fill(v,-100.)
        w=logits.softmax(1)
        if mode=="Invert":rates=rates*(1.-2.*self.wave[None,:,None].to(x))
        if mode=="Only":w=torch.cat([w[:,:-1]*0.,w[:,-1:]*0.+1.],1)
        if mode=="Bayes":w=torch.cat([prob,prob[:,:1]*0.],1)
        v=(w[:,:,None]*rates).sum(1)
        return v,views,r
