"""Innovation law, finite-clock continuation and observable decision.

No per-condition fit. Training losses can use simulated siblings.
The probabilistic predictions use the transposed
system solve on the adjoint of the chosen action. There are no hidden
parent values substituted into a forecast.
"""
import numpy as np
import torch
from torch import nn
from . import innovation as Z
K,O,I,M,L,E,C,D,F=Z.K,Z.O,Z.I,Z.M,Z.L,Z.E,Z.C,Z.D,Z.F

NAMES=("Flow","NoPhase","NoBand","NoClock","NoRate","NoShape","NoVariance",
       "NoBank","NoTransport","NoPair","Ablate","Static","Weak","Early","Late",
       "Light","Wide","One","Thin","Dense","Fixed","Wrong","Long","Scalar","Local",
       "Lead","Detached","Hard","Shallow","Flat","Marginal","Zero","Skip","Rounded",
       "Field","Narrow","Simple","Direct","Full","Separate","Second","Slope","Order",
       "Virtual","Prior","Strong","Equal","High","Only","Scale","Cross","Common",
       "Loud","Pure","Large","Sharp","Fast","Soft","Pair","LateLoss","Global")


def masks():
    # Five physical actions, with no overlap among the four subdivisions.
    r=np.arange(16).reshape(2,2,2,2).transpose(0,2,1,3).reshape(4,4)
    a=np.zeros((5,160),np.float32)
    a[0,I.CORE]=1.
    for j,k in enumerate(r):
        a[j+1,I.CORE[k]]=1.
    assert np.array_equal(a[1:].sum(0),a[0])
    return torch.from_numpy(a)


class Predictor(Z.Model):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        self.register_buffer("measure",masks())
        # For the transpose solve, each ordered layer
        # acts on earlier depths using constant precompiled indices.
        for i,label in enumerate(("Full","NoPhase","NoBand")):
            _,_,sgn=F.routes(label)
            self.register_buffer("sign"+str(i),torch.as_tensor(sgn,dtype=torch.float32))
        if name=="Shallow":
            self.read=nn.Sequential(nn.Linear(424,320),*(C.Unit(320)for _ in range(3)),
                                    nn.LayerNorm(320),nn.Linear(320,384))
        if name=="Pure":
            self.read=nn.Sequential(nn.Linear(424,384),*(C.Unit(384)for _ in range(3)),nn.LayerNorm(384))

    def extract(self,x):
        z,f,g=self.coordinates(x)
        a,b=self.parts.unbind()
        # Materialize only the two needed matrix products. Augment the
        # observed levels and missingness mask with a contrast-aware transform.
        get=lambda v:v[:2].permute(1,0,2).reshape(84,168)
        u=z[:,:,:84]
        t=z[:,:,252:253]
        h=(1.-t)*(u@get(a))+t*(u@get(b))
        if self.name=="NoBank":
            h=z[:,:,:168]
        if self.name=="Common":
            a,b=h.chunk(2,2)
            h=torch.cat((a,a-b),2)
        if self.name=="Cross":
            h=torch.cat((h[:,:,:84],z[:,:,:84]),2)
        context=self.read(torch.cat((z,h),2))
        rep=self.out(context)
        idx=self.restore[None].expand(len(x),-1,-1)
        return torch.gather(rep,2,idx)*f*g[:,None],g,context

    def bridge(self,x):
        joint,alpha,jerk,beta=K.statistic(x,self)
        if self.name=="NoClock":
            return joint*0.+1.
        if self.name=="Second":
            joint=(alpha*beta).pow(3.)
        if self.name=="Slope":
            joint=beta.pow(6.)
        # The same dimensionless statistic at every site and in every
        # family. No archive has its own calibrated switching rule.
        cutoff=.417 if self.lag==2 else .42
        if self.name=="Soft":
            cutoff*=.82
        if self.name=="Hard":
            cutoff*=1.21
        q=(joint/(cutoff**6)).clamp_max(1.)
        return q*q*(3.-2.*q)

    def influences(self,w,z,kind):
        # z is a row functional, not an observed strip. T is strictly
        # lower block triangular in the five physical depths.
        sign=self.edges.sgn
        if kind=="NoPhase":
            sign=sign*self.sign1.ne(0)
        if kind=="NoBand":
            sign=sign*self.sign2.ne(0)
        v=w.index_select(1,self.edges.right).reshape(-1,128,6)*sign
        out=z.clone()
        idx=self.edges.left.view(4,32*6)
        for d in (3,2,1,0):
            # Work backwards. Each functional r has r_i += r_j T_ji
            # for j at depth d+2 and i strictly before j.
            y=out[:,:,(d+1)*32:(d+2)*32,None]*v[:,None,32*d:32*(d+1)]
            key=idx[d].view(1,1,-1).expand(y.size(0),y.size(1),-1)
            out=out.scatter_add(2,key,y.flatten(2))
        return out

    @torch.no_grad()
    def recoverable(self,x,forecast,q):
        # Conditional Gaussian approximation for a fixed action. Under
        # a zero action strict improvement is impossible even with ties.
        s,m,v,w,l,g=q.split((9,160,640,384,160,1),1)
        alpha=self.bridge(x)
        z=x.index_select(1,self.stencil[:2].flatten()).view(len(x),2,-1)
        rate=40.*(z[:,0]-z[:,1]).square().mean(-1,keepdim=True).sqrt()
        gain=alpha*g+(1.-alpha)*rate
        d=self.scales.square()*l.exp()*gain.square()
        action=forecast[:,None]*self.measure
        value=action.square().sum(2)
        rhs=action@self.chart.T
        result=[]
        for label in ("Full","NoPhase","NoBand","Diagonal"):
            r=self.influences(w,rhs,label) if label!="Diagonal" else rhs
            var=(d[:,None]*r.square()).sum(-1)
            h=value*.5/var.clamp_min(1.e-30).sqrt()
            prob=.5+.5*torch.erf(h/np.sqrt(2.))
            result.append(torch.where(value>0.,prob,torch.zeros_like(prob)))
        return torch.cat(result,1)


def objective(p,y,q,net):
    name=net.name
    s,m,v,w,l,g=q.split((9,160,640,384,160,1),1)
    c=net.core
    u=p if name=="Direct" else m
    e=u-y
    point=e.index_select(1,c)
    truth=C.score_terms(p.index_select(1,c),y.index_select(1,c))
    binary=nn.functional.binary_cross_entropy_with_logits
    risk=(point.square().mean(1)+.001).sqrt().mean()+.19*e.square().mean()
    view=((v.reshape(-1,4,160)-y[:,None]).square().mean(-1)+.005).sqrt().mean()
    head=.14*binary(s[:,:5],truth[:,:5])+.035*nn.functional.smooth_l1_loss(s[:,5],truth[:,5])
    out=risk+.13*view+head+.044*Z.confidence(p,y,s,c)
    r=Z.relative(e,y,net)
    w0=.36
    if name=="Weak":
        w0=.145
    if name in ("Strong","Global","Dense"):
        w0=.55
    if name=="NoPair":
        w0=0.
    mix=.22 if name not in ("Global","Equal") else 0.
    if name=="Pair":
        mix=.61
    out=out+.033*r[:,0].mean()+w0*((1.-mix)*r[:,1:].mean()+mix*r[:,1].mean())
    z=(m-y)@net.chart.T
    if name=="Detached":
        z=z.detach()
    if name=="Fixed":
        g=g*0.+1.
    if name in ("Scalar","NoTransport"):
        w=w*0.
    z=z/g
    h=torch.cat([z[:,:32],z[:,32:]-net.edges.apply_edges(w,z)],1)
    innovation=(h.square()*(-l).exp()/net.scales.square()+l).mean()+.045*w.square().mean()
    coeff=.25
    if name=="Light":
        coeff=.105
    if name=="High":
        coeff=.43
    if name=="NoTransport":
        coeff=0.
    if name=="Dense":
        a=lambda v:O.contrast(v).square().mean((1,3))
        innovation=.72*innovation+.28*(a(h)/a(z.detach()).clamp_min(.0002))[:,1:].mean()
    if hasattr(net,"coeff") and name!="NoTransport":
        coeff=net.coeff
    return out+coeff*innovation


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if name not in NAMES:
        raise ValueError(kind)
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Predictor(name,mode,w,d,data),objective
