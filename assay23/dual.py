"""Unmix updates on conditionally confusable ensembles of propagation laws.

A training gradient applied to one response changes another response in
proportion to the overlap of their inferred laws. The dual frame removes
that overlap in expectation. The conditional likelihood is computed on
the same 75 scalar observations as the forecasts.
"""
import torch
from torch import nn
from observatory.h22 import sector, balance, relay, reveals
from observatory.h15.source import norm, rms
from observatory.h15 import operator
from . import evidence as E
from . import transport as T

RULES=("DualFrame","Primal","Decouple","Paired","WeakDual","Shadow","Latent",
       "Reduced","Focus","Discern","FixedBasis","OffsetDual","Triple")


def factor(m,eps=.045):
    """Metric (M M^T + eps I)^-1 on a row of inferred law probabilities.

    M_ij = E[p_i(X)|j]. For independent examples X, X' from laws j,k
    E[K(X,X')|j,k] = (M^T (M M^T + eps I)^-1 M)_jk.
    """
    u,s,_=torch.linalg.svd(m.double(),full_matrices=False)
    return ((u*(s.square()+eps).rsqrt()[None,:])@u.T).to(m)


@torch.no_grad()
def metric(fit,model):
    groups=[]
    moment=[]
    for x,_ in fit:
        z=norm(x)[0]
        p=torch.cat([E.beliefs(t,model)[0] for t in z.split(512)])
        groups.append(p.mean(0))
        moment.append(p.T@p/len(p))
    mat=torch.stack(groups,1)
    cov=torch.stack(moment).mean(0)
    ridge={"WeakDual":.33,"Shadow":.005}.get(model.variant,.045)
    A=factor(mat,ridge)
    if model.variant=="Primal":A=torch.eye(len(A),device=mat.device)
    if model.variant=="Latent":
        # Preserve spectrum, randomize association to measured hypotheses.
        idx=torch.randperm(len(A),generator=torch.Generator().manual_seed(2293))
        A=A[idx][:,idx]
    avg=(A.T@cov@A).trace().sqrt()
    return dict(metric=A/avg,confusion=mat,diag=cov)


def reading(views,m):
    return views.gather(2,m.order.expand(len(views),-1,-1))*m.sign[None,:,None]


class Dual(sector.Model):
    def __init__(self,mode,data,kind="DualFrame",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,data["fit"],"Sector",h,k,depth)
        self.mode=mode
        self.variant=kind
        del self.map
        operator.register(self,E.make(mode,data["fit"],kind=="Decouple"))
        operator.register(self,metric(data["fit"],self))
        # Keep tangent dimension 4h at the readout. Only how it is
        # partitioned over shared and conditional directions differs.
        if h%8 or self.nlaws!=16:raise ValueError("16 sources, width multiple of 8")
        self.basis=nn.Linear(h,2*h//self.nlaws,bias=False)
        self.out=nn.Linear(4*h,500)
        self.out.weight.data.mul_(.12)
        self.out.bias.data.zero_()
        self.affinity=nn.Sequential(nn.Linear(16*3,48),nn.SiLU(),nn.Linear(48,4+4+1))
        self.affinity[-1].weight.data.mul_(.08)
        self.affinity[-1].bias.data.zero_()
        self.gain=nn.Parameter(torch.tensor(0.))
        self.risk=nn.Sequential(nn.Linear(52+2*h+32+6,64),nn.SiLU(),nn.Linear(64,8))

    def context(self,z,info):
        p,a,b=E.beliefs(z,self)
        axis=p@self.metric
        raw=(a-a.amax(1,keepdim=True)).clamp_min(-36.)
        # Separate linear-time and nonlinear-time conditional log scores.
        movement=raw[:,:,2]*.063
        bend=raw[:,:,3]*.063
        shift=self.affinity(torch.cat((axis,movement,bend),1))
        if self.variant=="FixedBasis":shift=shift*0.
        default=self.decision(info)
        group,early,late=(default+shift).split((1,4,4),1)
        return p,axis,group.sigmoid(),sector.split_channel(early,.01),sector.split_channel(late,.01)

    def branches(self,z,ctrl=None):
        x,info,rate=self.coordinates(z)
        p,axis,w,a,b=self.context(z,info)
        h=sector.lifted(x,2.*a)
        for layer in self.layers:
            h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        common=balance.lift(h,b.reshape(len(h),2,2).square().sum(-1).sqrt())
        if self.variant=="Reduced":axis=axis*0.
        if ctrl=="weak":axis=p
        if ctrl=="zero":axis=axis*0.
        if ctrl=="reverse":axis=-axis
        if ctrl=="isolate":common=common*0.
        cond=balance.lift(self.basis(h),axis)
        strength=2.*self.gain.sigmoid()
        if self.variant=="Focus":strength=strength*1.8
        if self.variant=="Triple":strength=strength*2.8
        v=self.out(torch.cat((common,cond*(self.h/cond.shape[-1]*16.)**.5*strength),-1))
        f=T.deorient(v,self.order,self.sign,w)*rate
        return f,(info,p,axis,w,a,b,h),rate

    def read(self,z):
        return self.branches(z)[0]

    def certify(self,z):
        full,(info,p,axis,w,a,b,h),rate=self.branches(z)
        t=full[:,self.central].detach()
        base=t.mean(1,keepdim=True)
        size=rms(t)
        speed=rms(z[:,:8]-z[:,8:16])
        u=torch.cat((w,base/rate,size/rate,rms(t-base)/rate,speed/rate,rate),1)
        feat=torch.cat((info,p,axis,h.mean(1),h.square().mean(1).clamp_min(1.e-8).sqrt(),u),1)
        return full,self.risk(feat.detach())


def value(f,y,z):
    """Predict signed advantage, event and effect size in the observation unit."""
    a=f.mean(1,keepdim=True)
    t=y.mean(1,keepdim=True)
    before=rms(y)
    speed=rms(z[:,:8]-z[:,8:16])
    full=before-rms(y-f)
    even=t.abs()-(t-a).abs()
    detail=rms(y-t)-rms((y-t)-(f-a))
    opp=rms(y+f)-rms(y-f)
    v=torch.cat((full,even,detail,opp),1)
    return torch.cat((v/(.037+speed+before), (v>0.).float()),1)


def loss(m,z,y,n):
    v,posterior=m.certify(z)
    rate=rms(z[:,:8]-z[:,8:16])
    err=reveals.joint_error
    a=v[:,m.central]
    t=y[:,:16]
    g=err(a,t,rate)
    x=v[-n:].reshape(n,5,100)
    target=y[-n:,16:516].reshape_as(x)
    g=g+.29*err(x,target,rate[-n:,None])
    g=g+.0725*err(x[:,2:]-x[:,1:-1],target[:,2:]-target[:,1:-1],rate[-n:,None])
    if m.variant=="Paired":
        g=g+.27*err(a-a.mean(-1,keepdim=True),t-t.mean(-1,keepdim=True),rate)
    if m.variant=="Discern":
        g=g+.28*(rms(t-a)/(.17+rate)).mean()
    if m.variant=="OffsetDual":
        g=g+.25*err(a.mean(1,keepdim=True),t.mean(1,keepdim=True),rate)
    ref=value(a.detach(),t,z)
    cert=(posterior[:,:4]-ref[:,:4]).square().mean()
    cert=cert+nn.functional.binary_cross_entropy_with_logits(posterior[:,4:],ref[:,4:])
    return g+.047*cert
