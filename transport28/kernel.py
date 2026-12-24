"""Two response estimates that share a learned coordinate system.

The signed component maps changes of an exterior through observable
directions of a paired tangent operator. A separate contextual field
recovers the common motion. We can switch off either supervision or the
signed feature. Both estimators use the same external-only decision rule.
"""
import torch
from torch import nn
from . import jacobi as L, robust as R
A,F,O,M,C,J,K=L.A,L.F,L.O,L.M,L.C,L.J,L.K
NAMES=("Anchor","General","Wide","Weak","Dominant","Tangent","Free","Relative",
       "Exposure","Nominal","Same","High","Flat","Contrast","Defer","Gradual",
       "Uniform","Lean","Shift","Stiff","Blind","Risk","Paironly")


class Paired(K.Coupled):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        size=512 if name=="Wide" else (256 if name=="Lean" else 384)
        self.kernel=nn.Linear(168,size,bias=False)
        self.amplitude=nn.Linear(384,size)
        self.steer=nn.Linear(size,160,bias=False)
        self.base=nn.Linear(384,160,bias=False)
        del self.out
        if name=="Lean":
            self.read=nn.Sequential(nn.Linear(424,384),*(C.Unit(384)for _ in range(3)),nn.LayerNorm(384))
        self.coeff={"Weak":.075,"High":.68,"Flat":0.,"Free":.0}.get(name,.27)

    def extract(self,x):
        z,f,g=self.coordinates(x)
        a,_=F.canonical(x)
        b=self.probability(a)[:,None]
        u=O.project(a,self.map)*f
        e=(1.-b)*(u@self.basis_in[0])+b*(u@self.basis_in[1])
        if self.style=="Uniform":
            e=z[:,:,:168]
        if self.style=="Same":
            e=e[:,:,:84].repeat(1,1,2)
        if self.style=="Contrast":
            e=e[:,:,84:].repeat(1,1,2)
        c=self.read(torch.cat([z,e],2))
        v=self.kernel(e)
        if self.style=="Blind":
            v=self.kernel(z[:,:,:168])
        w=self.amplitude(c)
        w=nn.functional.silu(w) if self.style in ("General","Flat","Relative") else w.tanh()
        action=self.steer(v*w)
        baseline=self.base(c)
        gain={"Dominant":.25,"Tangent":0.,"Shift":1.}.get(self.style,.65)
        raw=gain*baseline+action
        idx=self.restore[None].expand(len(x),-1,-1)
        return torch.gather(raw,2,idx)*f*g[:,None],g,c


def objective(p,y,q,net):
    name=net.style
    if name=="Free":
        s,m,v,_,_,_=q.split((9,160,640,384,160,1),1)
        r=C.objective(m,y,s,net,pair=False)
        a=((v.view(-1,4,160)-y[:,None]).square().mean(-1)+.005).sqrt().mean()
        return r+.13*a
    out=A.objective(p,y,q,net)
    if name=="Nominal":
        return out
    m=q[:,9:169]
    a,b=(O.contrast(t.index_select(1,net.core))for t in (m-y,y))
    power=lambda x:x.square().mean(-1)
    reference=power(b)
    denom=reference[:,:,1:]+reference[:,:,:1]*.00009+2.e-6
    if name=="Relative":
        denom=reference[:,:,1:]+1.e-6
    err=power(a[:,:,1:])/denom
    if name=="Stiff":
        err=err.mean(1,keepdim=True)
    score=(err+.001).sqrt()
    if name=="Paironly":
        score=score[:,:,:1]
    if name=="Risk":
        score=(1.+err).log()
    weight={"Gradual":.055,"Exposure":.48,"Defer":.095}.get(name,.215)
    return out+weight*score.mean()


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if name in NAMES:
        if data is None:
            w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
        else:
            w,d=O.design(data,mode),M.moments(data,mode)
        net,loss=Paired(name,mode,w,d,data),objective
    else:
        net,loss=L.build(mode,kind,data)
    assert isinstance(net.rule,R.Rule)
    return net,loss
