"""Estimate a local lagged response from odd and even exterior moments.

The observations contain levels at the last two times of each of five
windows at four different sites. Window centers used in this file are
all exterior. The only current-valued token contains the 75 paid values.
"""
import torch
from torch import nn
from torch.nn import functional as F
from . import network80 as n

ARMS=("Pencil80","Even80","Shuffle80","Flip80","Instant80")
W=48
C=96
ORDER=(0,3,1,4,2)


def unit(x):
    return n.ctr(x)/(n.ctr(x).square().mean(-1,True)+.0025).sqrt()


def views(t):
    h,q=n.unpack(t)
    # Restore the common mid-time signal. Relative scale w/v is explicit.
    level=h[...,:97]
    delta=h[...,97:194]
    alpha=(h[...,206:207]-h[...,205:206]-q[:,None,None,76:77]).clamp(-25.,25.).exp()
    # For permutation tests no information moves between records.
    mid=unit(level+.5*alpha*delta)
    signal=unit(delta)
    dm=unit(q[:,:33]+.5*q[:,33:66]*(-q[:,76:77]).clamp(-25.,25.).exp())
    return mid,signal,dm,q[:,33:66],h,q


class Pencil(nn.Module):
    """Factor a local conditional operator using exterior response moments.

    Six same/lagged correlations act on a packet-dependent test vector.
    The skew components reverse sign under time reversal of the data.
    All five controls have the same trainable shapes and code path.
    """
    def __init__(self,kind):
        super().__init__()
        assert kind in ARMS
        self.project=nn.Linear(97,W,bias=False)
        self.match=nn.Linear(33,W,bias=False)
        self.latent=nn.Linear(33,W,bias=False)
        self.damping=nn.Parameter(torch.zeros(W))
        self.path=n.mlp(8*W+16*2,256,C)
        self.context=n.mlp(n.HD,192,C)
        self.risk=n.mlp(n.QD,192,C)
        self.layers=nn.Sequential(n.Block(),n.Block(),n.Block())
        self.up=nn.Linear(2*C,128)
        self.output=n.decoder(256)
        self.read=nn.Linear(128,3)
        self.pos=nn.Parameter(torch.randn(21,128)*.05)
        self.register_buffer("idx",torch.tensor(ORDER if kind=="Shuffle80"else list(range(5))))
        self.register_buffer("use",torch.tensor(
            [float(kind!="Instant80"),float(kind!="Even80"),-1. if kind=="Flip80"else 1.]))

    def forward(self,t):
        m,d,x,v,h,q=views(t)
        h=h.index_select(2,self.idx)
        # Signs are omitted in this path. Absolute magnitudes and block
        # positions can still reveal direction, so this is a module test.
        env=torch.cat((h[...,:97].abs(),h[...,97:194].abs(),h[...,194:].abs()),-1)
        ctx=self.context(env).flatten(1,2)
        u=F.normalize(self.project(m.index_select(2,self.idx)),dim=-1)
        z=F.normalize(self.project(d.index_select(2,self.idx)),dim=-1)
        xi=F.normalize(self.match(x),dim=-1)[:,None,None,:]
        eta=F.normalize(self.latent(v),dim=-1)[:,None,None,:]
        # The local lag tau=5 is observed, including its orientation.
        # Causal and reverse halves use the same end conditions.
        zv=torch.cat((z[:,:,:1]*0.,z[:,:,:-1]),2)
        zn=torch.cat((z[:,:,1:],z[:,:,-1:]*0.),2)
        mu=torch.cat((u[:,:,:1]*0.,u[:,:,:-1]),2)
        mn=torch.cat((u[:,:,1:],u[:,:,-1:]*0.),2)
        history,odd,direction=self.use.unbind()
        def dot(a,b):
            return (a*b).sum(-1,True)
        def skew(a,b,c):
            return (a*dot(b,c)-b*dot(a,c))*odd*direction
        def sym(a,b,c):
            return a*dot(b,c)+b*dot(a,c)
        local=skew(z,u,xi)
        mem=skew(z,zv,eta)+skew(zn,z,eta)
        transport=skew(u,mu,xi)+skew(mn,u,xi)
        even=sym(z,zv,eta)+sym(zn,z,eta)
        dz=z*dot(z,eta)
        du=u*dot(u,xi)
        shift=sym(u,z,eta)*direction*odd
        fused=(dz+local+mem)*self.damping.sigmoid()
        target=n.ctr(h[...,178:194])
        # Same-time conditional regression and a signed level response.
        a=target*dot(z,eta)
        b=(target*dot(u,xi)-n.ctr(h[...,81:97])*dot(z,xi))*odd*direction
        parts=torch.cat((local,mem,transport,even,dz,du,shift,fused,a,b),-1)
        op=self.path(parts.flatten(1,2))
        k=self.risk(q)
        query=self.up(torch.cat((k,k),-1))
        tokens=self.up(torch.cat((ctx,op),-1))*history
        z=self.layers(torch.cat((query[:,None],tokens),1)+self.pos)[:,0]
        res=n.output(self.output(torch.cat((z,query),1)))
        # Read response contrasts through explicit filtered correlations.
        weights=self.read(z).tanh()[:,None,:]
        modes=torch.stack((a.mean((1,2)),b.mean((1,2)),
                           (target*dot(zn-zv,eta)).mean((1,2))*odd*direction),-1)
        return res+(weights*modes).sum(-1)*history


def make(kind):
    if kind in ARMS:return Pencil(kind)
    return n.make(kind)
