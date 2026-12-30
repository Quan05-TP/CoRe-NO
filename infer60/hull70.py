"""Learn conditional supporting planes of the geometric risk, not a residual.

Every probe is a feasible convex mixture. A training label is the signed,
bounded advantage of changing from that probe to a vertex. The per-probe
conditional risk relative to the flat field is learned in the same units.
Only exterior summaries and one purchased packet condition the heads.
"""
from itertools import combinations,combinations_with_replacement
import torch
from torch import nn
from torch.nn import functional as F
from . import exterior70 as e

K=e.K
PROBES=K+K*(K-1)//2+1
N=PROBES*(K+1)
SEED=703077
HEADS=("Tangent","NoSlope","NoTest","NoField","NoPast","Direct","StepGate","RawMLP","Vertex")
INPUT=e.INPUT
D=INPUT-16*K


def grid():
    eye=torch.eye(K)
    pair=torch.stack([.5*(eye[i]+eye[j])for i,j in combinations(range(K),2)])
    mid=eye.mean(0,True)
    p=torch.cat((eye,pair,mid))
    q=torch.stack([eye[list(i)].mean(0)for i in combinations_with_replacement(range(K),4)
                    if len(set(i))>=3 or (len(set(i))==2 and i[1]==i[2])])
    # Additional short moves in both orientations.
    w=torch.stack([.875*eye[i]+.125*eye[j]for i in range(K)for j in range(K)if i!=j])
    t=torch.cat((p,q,w))
    assert len(torch.unique(t,dim=0))==len(t)
    return p,t


def norm(x):
    return (x.square().mean(-1)+1.e-14).sqrt()


def risk(x):return .8*norm(e.ctr(x))+.2*norm(x)


def radius(v):
    # Use the same per-query scale across probes and signed secants.
    # This division never depends on the unobserved target.
    return risk(v).amax(-1,True).clamp_min(1.e-4)


def truth(v,target,probes):
    """Exact convex tangent values at each vertex relative to zero risk.

    L_ij = R(p_i) - <unit(Y - p_i),v_j - p_i> - R(0).
    Thus L_i(w) = sum_j w_j L_ij supports the relative risk at p_i.
    The residual at zero has a valid zero subgradient.
    """
    p=probes@v
    d=target[:,None,:]-p
    def labels(v,y,d):
        h=d/norm(d).unsqueeze(-1)
        r=norm(y)
        base=(h*y[:,None]).mean(-1,True)-r[:,None,None]
        return norm(d)-r[:,None],base-e.dot(h,v)/16.
    q,l=labels(v,target,d)
    a,t=labels(e.ctr(v),e.ctr(target),e.ctr(d))
    scale=radius(v)
    return (.8*a+.2*q)/scale,(.8*t+.2*l)/scale[:,:,None]


class Hull(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.method=name
        assert name in HEADS
        mask=torch.ones(D)
        if name in ("NoTest","NoPast"):mask[e.STATIC:]=0.
        if name=="NoPast":
            # Last two proposals are data-adapted in the current hole.
            gram=mask[26:e.STATIC].reshape(2,K,K)
            gram[:,3:]=0.
            gram[:,:,3:]=0.
        if name=="NoField":mask[-e.ANGLES:]=0.
        self.register_buffer("keep",mask)
        p,w=grid()
        self.register_buffer("probes",p)
        self.register_buffer("pool",w)
        dist=(w[None]-p[:,None]).abs().sum(-1)
        self.register_buffer("near",dist.min(0).values)
        self.net=nn.Sequential(nn.Linear(D,224),nn.SiLU(),nn.Linear(224,160),nn.SiLU(),
                               nn.Linear(160,N+K+4))
        if name=="RawMLP":
            self.raw=nn.Sequential(nn.Linear(K*16,112,bias=False),nn.Tanh(),
                                   nn.Linear(112,16,bias=False))

    def act(self,q,t):
        # Normalized score for each action. Under exact conditional values,
        # the plane envelope is a lower bound. A known risk at a probe
        # gives an upper bound by Lipschitz continuity (see HULL70.md).
        lower=(t@self.pool.T).amax(1)
        upper=torch.minimum(q[:,:K]@self.pool.T,q.amin(-1,True)+2.)
        upper=torch.cat((q,upper[:,PROBES:]),-1)
        estimate=(.5*(lower+upper)).clamp(-2.,2.)
        score=torch.cat((q,estimate[:,PROBES:]+.025*self.near[PROBES:]),-1)
        if self.method=="Vertex":return (-q[:,:K]/.025).softmax(1)
        if self.method=="NoSlope":return (-q/.025).softmax(1)@self.probes
        return (-score/.025).softmax(1)@self.pool

    def compute(self,row):
        v=row[:,D:INPUT].reshape(-1,K,16)
        if self.method=="NoPast":v=torch.cat((v[:,:3],v[:,3:]*0.),1)
        s=self.net(row[:,:D]*self.keep)
        q=s[:,:PROBES]
        q=q-q[:,1:2]    # flat response
        t=s[:,PROBES:N].view(-1,PROBES,K)
        # Pin each supporting plane at its probe.
        t=t-(t*self.probes).sum(-1,True)+q.unsqueeze(-1)
        w=self.act(q,t)
        if self.method in ("Direct","RawMLP"):w=s[:,N:N+K].softmax(1)
        if self.method=="StepGate":
            a=s[:,N:N+1].sigmoid()
            w=torch.cat((a,1.-a,torch.zeros_like(s[:,N+2:N+K])),1)
        y=(w.unsqueeze(-2)@v).squeeze(-2)
        if self.method=="RawMLP":y=y+e.ctr(self.raw(v.asinh().flatten(1)))
        return y,s[:,-4:],w,q,t

    def forward(self,row):return self.compute(row)[:3]


def objective(net,row,weight=.36):
    x=row[:,:INPUT]
    y=row[:,INPUT:]
    v=x[:,D:].view(-1,K,16)
    if net.method=="NoPast":v=torch.cat((v[:,:3],v[:,3:]*0.),1)
    pred,info,w,q,t=net.compute(x)
    with torch.no_grad():
        true,planes=truth(v,y,net.probes)
        err=norm(e.ctr(pred-y))
        refs=torch.stack((norm(e.ctr(y)),norm(e.ctr(y-v[:,0]))),-1)
        win=(err[:,None]<refs).float()
        diff=(refs-err[:,None])/(refs+err[:,None]+1.e-5)
    loss=risk(pred-y)/radius(v).squeeze(1).clamp_min(.10)
    cls=F.binary_cross_entropy_with_logits(info[:,:2],win)
    reg=(info[:,2:].tanh()-diff).square().mean()
    cal=(q-true).square().mean()
    plane=(t-planes).square().mean()
    aux=.02*(cls+reg)
    if net.method in ("Direct","RawMLP","StepGate"):return loss.mean()+aux
    if net.method in ("NoSlope","Vertex"):return .5*loss.mean()+aux+cal
    return .5*loss.mean()+aux+.5*(cal+plane)
