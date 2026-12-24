"""Conditional innovations on a nested sequence of measured subspaces.

The exterior and the hidden field have separately fixed physical bases.
Use the orthogonal projection of observed changes onto strip changes
as a signed reference. Model the remaining projected field and a
conditional residual from one single history with shared reflections.
"""
import numpy as np
import torch
from torch import nn
from . import affine as F
A,C,O,M,V=F.A,F.C,F.O,F.M,F.V


def filtration(mode):
    m,r=O.grid(mode)
    sites=A.I.sites()[A.I.arrays()[mode]]
    # The four orientations have their own missing values. Define a
    # unique footprint for each coordinate in the union.
    known={}
    for q in range(4):
        for j,k in enumerate(m[q]):
            if k==75:
                continue
            i,d,t=sites[k]
            point=(19-i if q&1 else i,19-d if q&2 else d,t)
            if j in known and point!=known[j]:
                raise ValueError("nonunique footprint")
            known[j]=point
    def stage(j):
        if j not in known:
            return 5
        i,d,t=known[j]
        if t<=-2:
            return 0
        axis=int(min(i,19-i)<6)
        return (1 if t<0 else 3)+axis
    # For each time, resolve coarse and fine directions across the gap.
    step=np.asarray([stage(j) for j in range(84)])
    idx=np.argsort(step,kind="stable")
    assert np.array_equal(np.sort(idx),np.arange(84))
    return m,r,idx,step


@torch.no_grad()
def estimate(data,mode):
    if data is None:
        return (torch.zeros(2,84,84),torch.zeros(2,84,160))
    m,r,idx,step=filtration(mode)
    device=data[0].device
    keep=torch.tensor(idx,device=device)
    trans=torch.tensor(r,device=device)
    pos=torch.tensor(m,device=device)
    matrices=[]
    for key,group in enumerate(data):
        n=0
        gram=torch.zeros((84,244),device=device,dtype=torch.double)
        for block in group[:49152].split(1536):
            z=block.flatten(0,1)
            a,rms=F.canonical(z[:,:75])
            s=O.project(a,pos).index_select(2,keep)
            t=torch.gather(z[:,None,75:].expand(-1,4,-1),2,
                           trans[None].expand(len(z),-1,-1))
            t=t/rms.clamp_min(1.e-6)[:,None]
            b=torch.cat((s,t),2).flatten(0,1).double()
            gram.add_(b[:,:84].T@b)
            n+=len(b)
        matrices.append(gram/n)
    cross=torch.stack(((matrices[0]+matrices[1])*.5,matrices[2]))
    h=cross[:,:,:84]
    l=torch.linalg.cholesky(h+.003*torch.eye(84,device=device,dtype=h.dtype))
    whiten=torch.linalg.inv(l).transpose(1,2)
    # The chart is field-signed, with a fixed orientation on the
    # quadratures. No label from a held out trajectory enters here.
    transform=whiten.transpose(1,2)@cross[:,:,84:]
    back=torch.argsort(keep)
    return whiten.index_select(1,back).index_select(2,back).float(),transform.index_select(1,back).float()


class Joint(F.Model):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        left,right=estimate(data,mode)
        self.register_buffer("temporal",left.transpose(0,1).reshape(84,168))
        self.register_buffer("response",right)
        self.register_buffer("stage",torch.tensor(filtration(mode)[3]))
        self.style=name
        self.read[0]=nn.Linear(424,384)
        self.factor=.65
        self.coeff=.27
        if name=="Thin":
            self.read=nn.Sequential(nn.Linear(424,320),*(C.Unit(320)for _ in range(3)),
                                    nn.LayerNorm(320),nn.Linear(320,384))
        if name=="Plain":
            self.factor=0.
        if name=="Deep":
            self.read.insert(4,C.Unit(384))
        if name=="Ridge":
            self.factor=1.
        if name=="Low":
            self.coeff=.095
        if name=="High":
            self.coeff=.5
        if name=="Linear":
            self.out=nn.Linear(384,160)

    def encode(self,x):
        a,r=F.canonical(x)
        p=self.probability(a)
        s=.075
        u=s*a+.5*p
        z,_,g=self.coordinates(u)
        raw=O.project(a,self.map)
        f=1.-2.*p[:,None]*self.flip
        if self.style=="Even":
            f=1.+0.*f
        left,right=(raw@self.temporal).chunk(2,2)
        k=p[:,None]
        code=((1.-k)*left+k*right)*f
        model=(1.-k)*(left@self.response[0])+k*(right@self.response[1])
        if self.style=="Flat":
            code=z[:,:,84:168]
        rates=O.project(a,self.map)
        if self.style=="Stage":
            code=code*(self.stage[None,None]<3)
        # Decision about reflection polarity comes from the temporal
        # covariance of a single input, never its physical origin.
        features=torch.cat([z,code,rates*f],2)
        h=self.read(features)
        update=self.out(h)*g[:,None]*f
        pre=self.factor*model*40.*s
        idx=self.restore.unsqueeze(0).expand(len(a),-1,-1)
        views=torch.gather(update+pre,2,idx)
        return a,r,p,u,g,h,views,idx

    def details(self,x):
        a,r,p,u,g,h,views,idx=self.encode(x)
        rate=r/.075
        t=self.bridge(x)
        local=.55*self.synchronous(u).mean(1).repeat(1,4)
        w=self.edges(h[:,0])
        l,b=self.spectral(h[:,0])
        mean=views.mean(1)
        pred=t*mean+(1.-t)*local
        def roi(q):
            return q.detach().index_select(-1,self.core)
        spread=(roi(views)-roi(mean)[:,None]).square().mean(1)
        power=((b.square()*l.detach().exp())@self.spatial)*g.square()
        logits=self.probe(torch.cat([h.mean(1).detach(),roi(pred),roi(pred).abs(),spread,
                                     roi(mean),roi(local),roi(power.log1p())],1))
        return (pred*rate,logits,mean*rate,views*rate[:,None],w,l,
                (g*rate).clamp_min(1.e-7),t,local*rate)


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    # H26's additional inverse transforms are unused by this chart.
    d=torch.zeros(2,3,84,84)
    w=O.design(data,mode) if data is not None else torch.zeros(84,84)
    return Joint(name,mode,w,d,data),A.objective
