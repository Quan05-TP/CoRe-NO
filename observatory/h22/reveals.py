"""Learn changes of signed response with a physical observation filtration.

The target is a five-channel space-time field. At a given spatial location
we regress signed harmonics at the SAME queried times regardless of when
the last observations arrive. The projected differences disentangle changes
in conditional forecasts from changes in forecast horizon. Raw snapshots,
signed moments, and unordered-prefix controls have identical architecture.
"""
import torch
import numpy as np
from torch import nn
from . import sector as S,balance as V,bank as B,movement as D
from ..h15.source import norm,rms
from ..h15 import operator

RULES=("Revelation","RandomReveal","BackwardReveal","NoReveal","DirectReveal",
       "NoTiming","NoChords","FinalReveal","NoSigned","NoTransport","EqualLevel",
       "SameStation","LossOnly")

def timeline(plan,kind="Revelation"):
    t=plan[:,2]
    a=sorted(set(t))
    if len(a)!=5:raise ValueError("frames")
    if kind=="RandomReveal":
        # Same number of observations per block, timing randomized among
        # locations. Do not move frames or change their physical coordinates.
        t=np.random.default_rng(758112).permutation(t)
    if kind=="BackwardReveal":t=-t
    if kind=="SameStation":
        # Spatial order, irrespective of time. All final sets are identical.
        order=np.lexsort((t,plan[:,0],plan[:,1]))
        t=np.sort(t)[np.argsort(order)]
    a=sorted(set(t))
    return np.stack([t<=cut for cut in a])

def prefix_filters(fit,masks,ridge=.006):
    # Strip the additive gauge separately at each stage. Innovations inside
    # the next batch condition only on formerly available readings.
    n=masks.shape[1]
    dev=fit[0][0].device
    C=torch.zeros((n,n),device=dev,dtype=torch.float64)
    for x,_ in fit:
        z=norm(x.double())[0]
        C+=z.T@z/(len(fit)*len(z))
    C+=ridge*torch.eye(n,dtype=C.dtype,device=dev)
    masks=torch.as_tensor(masks,dtype=C.dtype,device=dev)
    H=torch.diag_embed(masks)-masks[:,:,None]*masks[:,None,:]/masks.sum(-1)[:,None,None]
    G=H@C@H
    I=torch.eye(n,dtype=C.dtype,device=dev)
    # Conditional linear interpolation of the complete observed contrast.
    M=H@torch.linalg.solve(G+I-H,H@C)
    # Full positive-definite signal apart from the unobservable constant.
    P=I-1./n
    M=M@P
    J=torch.cat((M[:1],M[1:]-M[:-1]))
    return H.float(),M.float(),J.float()

def frame_basis():
    # Signed, invertible time coordinates. The middle quadrature uses
    # contiguous differences. The odd delay sign is fixed by time order.
    D=np.array([[1.,0,0,0,0],[0,1,1,1,1],[0,1,0,-1,0],[0,0,-1,0,1],[0,1,-1,1,-1]])
    T=D/np.linalg.norm(D,axis=1,keepdims=True)
    return torch.tensor(T,dtype=torch.float32)

def signature(f,T):
    # Retain signed average and the mean-free part in a common unit.
    v=f.reshape(-1,5,100)
    a=T@v
    c=a.mean(-1,keepdim=True)
    d=a-c
    return torch.cat((c*5.,d),-1)

class Reveal(S.Model):
    def __init__(self,mode,fit,kind="Revelation",h=112,k=24,depth=3):
        super().__init__(mode,fit,"Sector",h,k,depth)
        if kind not in RULES:raise ValueError(kind)
        self.variant=kind
        plan=B.geometry(mode)[0]
        masks=timeline(plan,kind)
        H,M,J=prefix_filters(fit,masks)
        operator.register(self,dict(prefix=H.contiguous(),conditional=M.contiguous(),
            changes=J.permute(1,0,2).flatten(1).contiguous(),
            present=torch.as_tensor(masks,dtype=torch.float32),harmonic=frame_basis()))
        del self.map
        self.out=nn.Linear(4*h,500)
        self.out.weight.data.mul_(.12)
        self.out.bias.data.zero_()
        # Two channels carry both a unit-normalized innovation and the
        # measured relative size at all five increments, prior to pooling.
        self.causal=nn.Linear(3*self.s+10,h,bias=False)
        self.causal.weight.data.mul_(.46)
        self.stage=nn.Linear(2*self.s+5,h,bias=False)
        self.stage.weight.data.mul_(.23)
        self.extra=nn.Linear(h,12)
        i,j=np.indices((10,10))
        depth_index=np.minimum.reduce((i,j,9-i,9-j))
        zones=np.eye(5)[depth_index.ravel()]
        self.register_buffer("shell",torch.as_tensor(zones/zones.sum(0),dtype=torch.float32))
        self.extra.weight.data.mul_(.1)
        self.extra.bias.data.zero_()
        self.transform=nn.Linear(h,5*2)
        self.transform.weight.data.mul_(.2)
        self.transform.bias.data.zero_()
        self.register_buffer("cuts",torch.tensor([1,3,4],dtype=torch.long))

    def history(self,z):
        # Three distinct information cuts. Compute each net on its
        # own mean and scale so that no outside readings are available.
        sel=self.cuts
        x=(z@self.prefix[sel].transpose(0,1).reshape(75,-1)).reshape(len(z),3,75)
        size=self.present[sel].sum(1)
        s=(x.square().sum(-1,keepdim=True)/size[:,None]).clamp_min(1.e-14).sqrt()
        return x/s,s,self.present[sel]
    def flags(self,z,j):
        mask=self.present[j]
        u=(z@self.changes).view(len(z),5,75)
        valid=(self.present[:,None]<=mask[None]).all(-1).T
        u=u*valid[:,:,None]
        w=rms(u)
        v=u/(w+.00008)
        # Every new reading affects a whole field, with sign.
        a=torch.cat([(v[:,:2].sum(1,keepdim=True)),v[:,2:4].sum(1,keepdim=True),v[:,4:]],1)
        n=len(z)
        x=(a@self.mat).view(n,3,self.g,self.s).transpose(1,2).flatten(2)
        m=w[:,:,0]
        code=torch.cat([x,torch.cat((m,.18*(m+.0005).log()),1)[:,None].expand(-1,self.g,-1)],-1)
        return self.causal(code)
    def propagate(self,z,j):
        mask=self.present[j]
        seen=(mask@self.mat.abs()).view(len(z),self.g,self.s)
        previous=(z@self.conditional.transpose(0,1).reshape(75,-1)).view(len(z),5,75)
        # Take only the active prefix prediction for the missing contrasts.
        w=j[:,None,None].expand(-1,1,75)
        pred=previous.gather(1,w).squeeze(1)
        # Use the prefix-conditional estimate for missing drift terms.
        # The speed of an all-missing pair of recent readings is unknown.
        # Filling it with zeros would shut off the entire early prediction.
        x,info,rate=self.coordinates(pred)
        p,a,b=self.routing(info)
        detail=((pred-z)@self.mat).view_as(seen)
        one=(torch.arange(5,device=z.device)==j[:,None]).float()
        tag=self.stage(torch.cat([seen,detail,one[:,None].expand(-1,self.g,-1)],-1))
        f=self.flags(z,j)
        if self.variant=="NoChords":f=f*0.
        if self.variant in ("NoReveal","LossOnly"):f=f*0.;tag=tag*0.
        h=S.lifted(x+tag+f,2.*a)
        for layer in self.layers:
            h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        v=self.out(V.lift(h,b))
        signed=v.gather(2,self.order.expand(len(z),-1,-1))*self.sign[None,:,None]
        u=(1.-p)*signed[:,:8].mean(1)+p*signed[:,8:].mean(1)
        h0=(1.-p)*h[:,:8].mean(1)+p*h[:,8:].mean(1)
        if self.variant=="EqualLevel":rate=rate*0.+.25
        return u*rate,self.extra(h0),self.transform(h0)
    def field(self,z):
        j=torch.full((len(z),),4,dtype=torch.long,device=z.device)
        return self.propagate(z,j)[0]
    def forward(self,z):
        return self.field(z)[:,self.central]

    def early(self,x):
        # x is the raw observation vector, in physical units. No exterior
        # mean, scale or feature computed from a subsequent reading.
        mask=self.present[self.cuts[:2]].double()
        seen=x.double()[:,None]*mask
        mean=seen.sum(-1,keepdim=True)/mask.sum(1,keepdim=True)
        dif=seen-mean*mask
        size=(dif.square().sum(-1,keepdim=True)/mask.sum(1,keepdim=True)).clamp_min(1.e-28).sqrt()
        prefix=(dif/size).float()
        size=size.float()
        index=self.cuts[:2][None].expand(len(x),-1).reshape(-1)
        p,q,r=self.propagate(prefix[:,:2].reshape(-1,75),index)
        return (p.view(-1,2,500)*size[:,:2],q.view(-1,2,12),r.view(-1,2,10))

    def train_path(self,z):
        # Evaluate old and middle forecasts on a quarter of each source,
        # selecting one index per quartet and staggering between epochs by
        # randomizing the representative. The full snapshot uses all rows.
        n=len(z)
        group=torch.arange(n//4,device=z.device)
        idx=4*group+torch.randint(4,(n//4,),device=z.device)
        q,size,_=self.history(z.index_select(0,idx))
        j=torch.cat([torch.full((n,),4,device=z.device,dtype=torch.long),
                     1+2*(group%2)])
        lo=(group%2).view(-1,1,1)
        past=q.gather(1,lo.expand(-1,1,75)).squeeze(1)
        out,value,moment=self.propagate(torch.cat([z,past],0),j)
        unit=size.gather(1,lo).squeeze(1)
        return out[:n],out[n:]*unit,idx,value[n:],moment[n:]

def value_pair(old,updated,truth,reduce=rms):
    # Well-defined even for an identically zero signal. Neither target
    # needs global energy of the entire observation record. Both are
    # bounded by 1, including the revision (triangle inequality).
    e=reduce(old-truth)
    f=reduce(updated-truth)
    m=reduce(updated-old)
    s=(e+f).clamp_min(1.e-12)
    return torch.cat(((e-f)/s,m/s),-1)

def depth_value(old,updated,truth,shell):
    def norm(x):
        return (x.square()@shell).clamp_min(1.e-24).sqrt()
    return value_pair(old[...,-100:],updated[...,-100:],truth[...,-100:],norm)

def joint_error(a,b,speed):
    u=.22*torch.sqrt((speed+.000004).clamp(.00003,.9))+.10*speed
    return (rms(a-b)/(u+rms(b))).mean()

def objective(m,z,y,n):
    f,prior,idx,value,moment=m.train_path(z)
    rate=rms(z[:,:8]-z[:,8:16])
    a=f[:,m.central]
    t=y[:,:16]
    err=joint_error(a,t,rate)
    if not n:raise ValueError("dense")
    v=f[-n:].reshape(n,5,100)
    truth=y[-n:,16:516].reshape(n,5,100)
    err=err+.29*joint_error(v,truth,rate[-n:,None])
    err=err+.0725*joint_error(v[:,2:]-v[:,1:-1],truth[:,2:]-truth[:,1:-1],rate[-n:,None])
    if m.variant in ("NoReveal","FinalReveal"):return err
    past=prior[:,m.central]
    t0=t.index_select(0,idx)
    v0=a.index_select(0,idx)
    w=rate.index_select(0,idx)
    anchor=past.detach()
    r=t0-anchor
    loss=joint_error(past,t0,w)
    if m.variant=="DirectReveal":return err+.17*loss
    # Jointly reward sign-correct revisions over the coarser reading set.
    # Residuals are taken in identical physical units and timestamps.
    div=.22*torch.sqrt(w.clamp(.00003,.9))+.1*w
    e=rms(r)+div
    corr=(v0-anchor)/e
    observed=r/e
    scale=rms(observed)
    sign=(corr*observed).mean(1,keepdim=True)/(.15+rms(corr))
    lost=scale-sign
    if m.variant=="NoSigned":lost=lost*0.
    decision=value_pair(anchor,v0,t0)
    cost=(value[:,:2]-decision.detach()).square().mean()
    # The revision is a signed harmonic forecast in its own right.
    # Include points with weak or zero final motion.
    k=n//4
    target=truth.reshape(n,500).index_select(0,idx[-k:]-(len(z)-n))
    old=prior[-k:]
    full=f.index_select(0,idx[-k:])
    goal=depth_value(old,full,target,m.shell)
    cost=.5*(cost+(value[-k:,2:]-goal.detach()).square().mean())
    sig=lambda t:signature(t,m.harmonic)
    y0=sig(target-old.detach())
    x0=sig(full-old.detach())
    size=(rms(y0)+div[-k:,None])
    chord=(rms(x0-y0)/size).mean()
    # Predict how much the new readings will revise each frequency, from
    # the earlier observations alone. Detached realized targets.
    goal=value_pair(sig(old),sig(full),sig(target)).flatten(1).detach()
    monitor=(moment[-k:]-goal).square().mean()
    if m.variant=="NoTiming":chord=chord*0.
    if m.variant=="NoTransport":chord=chord*0.;lost=lost*0.
    return err+.16*loss+.094*lost.mean()+.10*chord+.04*cost+.018*monitor
