"""Learning a transportable correction in a partially observed episode.

Fit a signed cross-moment operator to residuals at *other* centers in the
observed exterior. Partial out the spatial increment before estimating the
second operator. The regularization and response features are trained across
source trajectories. There is no gradient step on the public archive.
"""
import torch,numpy as np
from torch import nn
from . import inputs83 as x
from .network80 import ctr

ARMS=("Innovation83","Spatial83","Joint83","Replay83","Attention83","Direct83")
W=32
K=x.K
WIDTH=96
R=20


def dot(z,y):return (z*y).mean(-1,True)
def amp(z):return (dot(z,z)+.000004).sqrt()
def unit(z):return z/(.02+amp(z))
def dense(a,b,c):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))
def signed(a,c):return nn.Linear(a,c,bias=False)


def inverse(G,reg,eye,iters=6):
    # Positive ridge, normalized by a bound on lambda_max. Six Newton
    # iterations represent a finite spectral filter, including at rank loss.
    norm=G.diagonal(dim1=-2,dim2=-1).sum(-1,True)[...,None]+reg
    A=G+reg*eye
    V=eye/norm
    for _ in range(iters):
        V=V@(2.*eye-A@V)
    return (V+V.transpose(-1,-2))*.5


def condition(A,B,Y,ridge,eye,mode):
    # G is spatial. Residualize the temporal features before using them.
    # Axes are [episode, orientation, historical window, feature].
    H,Q=A[:,:,:R],A[:,:,R:]
    G=H@H.transpose(-1,-2)
    w=inverse(G,ridge[...,0:1],eye)
    alpha=Q@H.transpose(-1,-2)@w
    C=B[:,:,:R]
    z=B[:,:,R:]
    U=G@w
    # The spatial arm instead fits a second nonlinear dictionary of
    # spatial features. A joint arm skips partialling out. All use the same
    # optimizer and can calibrate the regularization from the full history.
    residual=mode[0]
    V=C-residual*(U@C)
    t=z-residual*(alpha@C)
    F=V@V.transpose(-1,-2)
    iv=inverse(F,ridge[...,1:2],eye)
    beta=t@V.transpose(-1,-2)@iv
    first=alpha@Y
    change=beta@(Y-residual*(U@Y))
    variance=(dot(t,t)*W-(beta@V*t).sum(-1,True)).clamp_min(0.)
    test=(dot(Q,Q)*W-(alpha@H*Q).sum(-1,True)).clamp_min(0.)
    stats=torch.cat((test,variance,amp(first),amp(change),amp(alpha),amp(beta),
                     amp(t),amp(V).mean(-2,True)),-1)
    return first,change,stats


class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in ARMS
        self.name=name
        mode=(float(name!="Joint83"),float(name=="Spatial83"),float(name=="Replay83"),
              float(name=="Attention83"),float(name=="Direct83"),1.)
        self.register_buffer("mode",torch.tensor(mode))
        self.register_buffer("time",torch.ones(1))
        u,t=x.orbits()
        self.register_buffer("data",torch.tensor(u))
        self.register_buffer("field",torch.tensor(t))
        self.register_buffer("restore",torch.tensor(np.argsort(t)))
        self.register_buffer("eye",torch.eye(R))
        self.register_buffer("order",torch.arange(R))
        self.register_buffer("prior",torch.tensor([0.,-.60,-.30,-.6,-.26,-.05]))
        self.spatial=signed(33+16,W)
        self.learn=signed(33+9+9,W)
        self.context=dense(x.CTX+4*K+4,WIDTH,WIDTH)
        self.weight=dense(WIDTH*2+3*K,WIDTH,K+2)
        self.modulate=nn.Linear(WIDTH,W*2)
        self.modtime=signed(W,W)
        self.value=signed(16+16,16)
        self.key=nn.Linear(W*2,64,bias=False)
        self.query=nn.Linear(W*2,64,bias=False)
        self.direct=signed(sum(x.S)+16,96)
        self.dgate=nn.Linear(WIDTH*2,96)
        self.read=signed(96,16)
        self.out=dense(WIDTH*2+8+5,128,7)
        self.shortcut=signed(16*4,16)

    def prepare(self,t):
        vals,e,p,y=x.read(t)
        z=vals[:,:,self.data].transpose(1,2)
        grid=p[:,:,:,self.field].permute(0,3,1,2,4)
        yy=y[:,:,self.field].transpose(1,2)
        err=amp(y[:,:,None]-p[:,:R]).squeeze(-1)
        tau=amp(y)
        risk=err.mean(1)/(tau.mean(1)+.035)
        by=err.reshape(-1,4,5,K).mean(2)
        scatter=by.std(1,unbiased=False)/(tau.mean(1)+.035)
        d,m,lag,acc=z.split(x.S,-1)
        # Replay weights can adapt to covariate shift. Exterior proxy targets
        # never enter the time, scale or coordinates of an incoming packet.
        similar=(e[:,:R]-e[:,R:])/(.42+e[:,:R].std(1,unbiased=False,keepdim=True))
        nearby=(-similar.square().mean(-1)).softmax(-1)[:,None]
        local=(nearby@err)/(.035+nearby@tau)
        # The zero estimator is retained as a reference for replay risk.
        # Its norm and overlap are constant. Use disagreement of the other
        # candidates and their mean energy instead.
        basis=p[:,:,:-1]
        cross=(basis*p[:,:,:1]).mean(-1)
        spread=amp(basis-basis.mean(2,True)).mean(2)
        mean=amp(basis.mean(2))
        rel=torch.cat((cross,spread),-1)
        norm=torch.cat((amp(basis).squeeze(-1),mean),-1)
        aux=torch.cat((dot(d,m),dot(d[...,:9],lag),dot(m[...,:9],acc),dot(d[...,:9],acc)),-1)
        c=torch.cat((e,norm,rel,risk[:,None].expand_as(norm),scatter[:,None].expand_as(norm)),-1)
        c=self.context(torch.cat((c[:,None].expand(-1,8,-1,-1),aux),-1))
        summary=torch.cat((c[:,:,:R].mean(2,True),c[:,:,R:]),-1)
        checks=torch.cat((risk[:,None],scatter[:,None],local),-1).unsqueeze(1)
        raw=self.weight(torch.cat((summary,checks.expand(-1,8,-1,-1)),-1))
        score=-11.*(.085+risk[:,None,None]).log()+self.prior
        weights=(score+raw[...,:K]).softmax(-1)
        ridge=.06+2.7*raw[...,K:].sigmoid()
        estimate=(grid*weights[...,None]).sum(-2)
        baseline=estimate[:,:,R:]
        # Support residuals are local normalizations of signed contrasts.
        Y=yy-estimate[:,:,:R]
        reg,meas=self.modulate(c).chunk(2,-1)
        identity=self.mode[1]
        source=torch.cat((m,lag,acc),-1)
        replace=torch.cat((d,d[...,:9],d[...,9:18]),-1)
        harmonic=self.learn(source+identity*(replace-source))
        z0=self.spatial(torch.cat((d,estimate),-1))
        A=unit(z0)*(.95+.44*reg.tanh())/W**.5
        seq=harmonic[:,:,:R].index_select(2,self.order).unflatten(2,(4,5))
        # A time-antisymmetric lag path in support space. Do not use the
        # subsequent requests as a feature of the current one.
        plus=torch.cat((seq[:,:,:,1:],seq[:,:,:,-1:]*0),3)
        minus=torch.cat((seq[:,:,:,:1]*0,seq[:,:,:,:-1]),3)
        arrival=self.modtime((plus-minus).flatten(2,3))
        lagged=torch.cat((arrival,harmonic[:,:,R:]*0),2)
        B=unit(harmonic+.31*self.time*lagged)*(.95+.44*meas.tanh())/W**.5
        return z,c,summary,baseline,estimate,Y,A,B,ridge

    def forward(self,t):
        z,c,s,base,full,Y,A,B,ridge=self.prepare(t)
        space,inc,risk=condition(A,B,Y,ridge,self.eye,self.mode)
        # Query-conditioned memory and a pointwise residual chart are shared
        # alternatives, also available as direct controls on the same input.
        obs=torch.cat((A,B),-1)
        keys=self.key(obs[:,:,:R])
        alpha=(self.query(obs[:,:,R:])@keys.transpose(-1,-2)*4.).softmax(-1)
        val=self.value(torch.cat((Y,full[:,:,:R]),-1))
        mem=alpha@val
        raw=self.direct(torch.cat((z[:,:,R:],base),-1))
        point=self.read(raw*(1.+self.dgate(s).tanh()))
        a,b,r=self.mode[2:5].unbind()
        score=torch.cat((s,risk,amp(base),amp(mem),amp(point),dot(base,space),dot(base,inc)),-1)
        v=self.out(score).tanh()
        u=inc*self.mode[5]
        # Matched readouts can also use exterior replay alone, multiple
        # attention temperatures, or pointwise predictions. Every branch
        # keeps the same four learnable channel maps in the final readout.
        old=Y.mean(2,True)
        vote=(Y*(dot(Y,base)/(.03+dot(base,base))).tanh()).mean(2,True)
        plain=(Y*alpha.transpose(-1,-2)).sum(2,True)
        sharp=(Y*(alpha.square()/alpha.square().sum(-1,True)).transpose(-1,-2)).sum(2,True)
        J=self.read(raw)
        T=self.read(raw.tanh())
        def branch(x,y,w):
            return torch.cat((x,y,w),-2)
        columns=((1.-a-b-r)*branch(space,u,mem)+a*branch(old,vote,plain)+
                 b*branch(mem,plain,sharp)+r*branch(point,J,T))
        joint=self.shortcut(torch.cat((base,columns.flatten(-2).unsqueeze(-2)),-1))
        vec=columns.unbind(2)
        extra=(1.-a-b-r)*point+a*(old+vote)+b*dot(mem,base).tanh()*mem+r*(T-J)
        stack=torch.cat((base,columns,extra,joint,(vec[0]+vec[1])[:,:,None]),-2)
        correction=(stack*v.transpose(-1,-2)).sum(-2,True)
        # A common response scale and no learned additive field bias.
        ans=ctr(base+correction)
        inv=self.restore[None,:,None].expand_as(ans)
        return ans.gather(-1,inv).mean(1).squeeze(1)


def make(name):return Model(name)
