"""Response estimation by learned lagged moment restrictions.

Only exterior corners contribute to condition moments. The last row is
the current packet, never an instrument or training target. Work in real
arithmetic with two coordinates per mode so every path uses CUDA graphs.
"""
from __future__ import annotations
import torch
from torch import nn
from . import basis91 as x
from .transfer83 import amp,dot,signed,dense
from .network80 import ctr

ARMS=("Moment111","Coincident111","Reverse111","Shuffled111","Attention111","NoPair111")
WIDTH=96
MODES=32
N=20
K=x.p.K


def prod(a,b):
    """Complex conjugate of a times b, packed real then imaginary."""
    u,v=a.chunk(2,-1)
    s,t=b.chunk(2,-1)
    return torch.cat((u*s+v*t,u*t-v*s),-1)


def apply(a,b):
    u,v=a.chunk(2,-1)
    s,t=b.chunk(2,-1)
    return torch.cat((u*s-v*t,u*t+v*s),-1)


def power(x):
    a,b=x.chunk(2,-1)
    return a*a+b*b


def index(order):
    # Same sites across lags of five, ten and fifteen frames.
    left=[]
    right=[]
    bucket=[]
    tm=[0,3,1,4,2]if order=="Shuffled111"else list(range(5))
    for d in (1,2,3):
        for group in range(4):
            for j in range(5-d):
                p=5*group+tm[j]
                q=5*group+tm[j+d]
                if order=="Reverse111":p,q=q,p
                if order in ("Coincident111","Attention111"):p=q
                left.append(p)
                right.append(q)
                bucket.append(d)
    mask=torch.tensor([[float(a==d)for a in bucket]for d in (1,2,3)])
    return torch.tensor(left),torch.tensor(right),mask/mask.sum(-1,True)


def estimate_iv(z,x,y,query,lam,src,dst,mask):
    """Regularized scalar GMM for each complex channel and orientation."""
    a=z.index_select(2,src)
    b=x.index_select(2,dst)
    c=y.index_select(2,dst)
    # Normalize by energy of the instruments in each moment equation.
    norm=mask@power(a)+.025
    r=mask@prod(a,b)
    s=mask@prod(a,c)
    xx=(power(r)/norm).mean(2,True)
    xy=(prod(r,s)/torch.cat((norm,norm),-1)).mean(2,True)
    yy=(power(s)/norm).mean(2,True)
    e=(mask@power(b)).mean(2,True)
    shrink=xx+lam*(.18+e)
    theta=xy/torch.cat((shrink,shrink),-1)
    # Diagnostics only. A high first stage cannot certify exogeneity.
    relevance=xx/(e+.025)
    fit=power(xy)/((xx+.005)*(yy+.005))
    fraction=xx/shrink
    return apply(query,theta),torch.cat((relevance,fit,fraction),-1)


def norm(z):return z/(.23+amp(z))


class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in ARMS
        self.name=name
        self.register_buffer("paired",torch.tensor(float(name!="NoPair111")))
        self.register_buffer("attend",torch.tensor(float(name=="Attention111")))
        self.register_buffer("active",torch.ones(1))
        self.register_buffer("times",torch.arange(N))
        a,b,c=index(name)
        for k,t in zip(("src","dst","mask"),(a,b,c)):self.register_buffer(k,t)
        self.register_buffer("data",torch.tensor(x.p.ch.table(14)))
        q,out=x.p.orbits()
        self.register_buffer("query",torch.tensor(q))
        self.register_buffer("restore",torch.tensor(out.argsort(1).copy()))
        self.register_buffer("prior",torch.tensor([0.,-.69,-.34,-.60,-.34,-.15]))
        self.seed=dense(x.p.CTX+4*K+2,WIDTH,WIDTH)
        self.score=dense(2*WIDTH+3*K,WIDTH,K+MODES+4)
        self.x=signed(x.p.MEAS+16,2*MODES)
        self.z=signed(x.D,2*MODES)
        self.y=signed(16*2,2*MODES)
        self.read=signed(2*MODES,16)
        self.modulate=nn.Linear(WIDTH,4*MODES)
        self.gain=dense(2*WIDTH+3*MODES+6,128,2*MODES+4)
        self.direct=signed(x.p.MEAS+16,192)
        self.style=nn.Linear(2*WIDTH,192)
        self.single=signed(192,16)
        self.mix=signed(16*4,16)

    def forward(self,t,report=False):
        raw,e,p,y,h=x.read(t)
        err=amp(y[:,:,None]-p[:,:N]).squeeze(-1)
        tau=amp(y)
        risk=err.mean(1)/(.02+tau.mean(1))
        scatter=err.unflatten(1,(4,5)).mean(2).std(1,unbiased=False)/(.02+tau.mean(1))
        other=p[:,:,:-1]
        mags=torch.cat((amp(other).squeeze(-1),amp(other.mean(2))),-1)
        inner=torch.cat((dot(other,p[:,:,:1]).squeeze(-1),amp(other-other.mean(2,True)).mean(2)),-1)
        var=e[:,:N].std(1,unbiased=False,keepdim=True)
        dist=((e[:,:N]-e[:,N:])/(.48+var)).square().mean(-1)
        near=(-dist).softmax(-1)[:,None]
        local=(near@err)/(.02+near@tau)
        features=torch.cat((e,mags,inner,risk[:,None].expand_as(mags),
              scatter[:,None].expand_as(mags),e[...,4:6].abs()),-1)
        f=self.seed(features)
        context=torch.cat((f[:,:N].mean(1,True),f[:,N:]),-1)
        logits,reg,blend=self.score(torch.cat((context,risk[:,None],
                      scatter[:,None],local),-1)).split((K,MODES,4),-1)
        init=-15.*(.055+risk[:,None]).log()+self.prior
        coeff=(init+logits).softmax(-1)
        estimate0=(coeff[...,None]*p).sum(2)
        estimate=estimate0[:,:,self.data[:,81:]-81].transpose(1,2)
        base=estimate[:,:,N:]
        actual=y[:,:,self.data[:,81:]-81].transpose(1,2)
        z=raw[:,:,self.query].transpose(1,2)
        packed=torch.cat((z,estimate),-1)
        # Common map from a single sparse packet. Only the instruments
        # and response encoders see historical surplus measurements.
        m,d,l=h.split((97,97,9),-1)
        def view(v):return v[:,:,self.data[:,:v.size(-1)]].transpose(1,2)
        history=torch.cat((view(m),view(d),view(l)),-1)
        u,v=self.modulate(f).chunk(2,-1)
        X=norm(self.x(packed))*(1.+.55*u[:,None].tanh())
        Z=norm(self.z(history))*(1.+.55*v[:,None,:N].tanh())
        Y=self.y(torch.cat((actual-estimate[:,:,:N],actual),-1))
        def windows(v):return v.index_select(2,self.times)
        xx=windows(X[:,:,:N])
        yy=windows(Y)
        zz=windows(Z)
        q=X[:,:,N:]
        lam=.004+.24*reg[:,None].sigmoid()
        transfer,diag=estimate_iv(zz,xx,yy,q,lam,self.src,self.dst,self.mask)
        # Attention control uses its own trained query and features. Its
        # moment diagnostics are unordered, as for the coincident model.
        attention=(((q@(xx+.40*zz).transpose(-1,-2))/(2*MODES)**.5).softmax(-1)@yy)
        effect=self.active*((1.-self.attend)*transfer+self.attend*attention)
        meta=context[:,None].expand(-1,8,-1,-1)
        code=self.direct(packed[:,:,N:])
        style=self.style(context)[:,None].tanh()
        point=self.single(code*(1.+style))
        curved=self.single(code.tanh()*(1.-style))
        checks=torch.cat((amp(point),amp(curved),amp(base),amp(effect),
                          amp(yy).mean(2,True),dot(point,base)),-1)
        g,mix=self.gain(torch.cat((meta,diag*self.active,checks),-1)).split((2*MODES,4),-1)
        change=self.read(effect*(1.+g.tanh()))
        reuse=self.mix(torch.cat((base,change,point,curved),-1))
        coeff=(mix+blend[:,None]).tanh().transpose(2,3)
        update=torch.cat((change,point,curved,reuse),2)
        ans=ctr(base+(update*coeff).sum(2,True))
        pred=ans.gather(-1,self.restore[None,:,None].expand_as(ans)).mean(1).squeeze(1)
        if not report:return pred
        return pred,diag.reshape(len(t),8,3,MODES).mean((1,3)),estimate0[:,N]


def make(name):return Model(name)
