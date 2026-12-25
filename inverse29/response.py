"""Operator learned on physical perturbations, conditional on exterior histories.

Start with a split into a sensor's mean level and temporal innovations.
One bank of learned linear maps reads these quantities. A second learns
the local sensitivity to each direction. Sharing the sensitivity across
neighboring increments is an explicit debiasing hypothesis, never an
assumption that two test cases come from the same system.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import intake as I, orbit as O, channels as C
from transport28 import affine as F


def maps(mode):
    x=I.sites()[I.arrays()[mode]]
    order=list(map(tuple,x))+[None]*9
    indices,undo=O.grid(mode)
    for a in range(4):
        ra=x.copy()
        if a&1:ra[:,0]=19-ra[:,0]
        if a&2:ra[:,1]=19-ra[:,1]
        for i,j in enumerate(indices[a]):
            if j==75:continue
            if order[i] is not None:assert tuple(ra[j])==order[i]
            else:order[i]=tuple(ra[j])
    table=np.zeros((84,84))
    for i,r in enumerate(order):
        if r is None:continue
        group=[j for j,s in enumerate(order) if s is not None and r[:2]==s[:2]]
        table[i,group]=1./len(group)
    assert np.allclose(table@table,table)
    return indices,undo,table


@torch.no_grad()
def regression(mode,data):
    # Conditional whitening jointly on observed changes and levels.
    # Use a linear effect estimator on centered sources and on within-
    # intervention changes as a reusable initialization for propagation.
    if data is None:
        return torch.zeros(84,84),torch.zeros(2,84,160)
    ind,restore,_=maps(mode)
    device=data[0].device
    ind=torch.as_tensor(ind,device=device)
    restore=torch.as_tensor(restore,device=device)
    moments=torch.zeros(2,84,244,dtype=torch.double,device=device)
    n=0
    for z in data:
        for batch in z[:32768].split(4096):
            a=batch.flatten(0,1)
            x,r=F.canonical(a[:,:75])
            x=O.project(x,ind)
            y=(a[:,75:]/r.clamp_min(1.e-6)).index_select(1,restore.flatten()).view(-1,4,160)
            v=torch.cat((x,y),2).double().reshape(-1,4,4,244)
            w=v-v.mean(1,keepdim=True)
            for j,u in enumerate((v,w)):
                m=u.reshape(-1,244)
                moments[j]+=m[:,:84].T@m
            n+=x.shape[0]*4
    moments/=n
    l,b=torch.linalg.eigh(moments[0,:,:84])
    white=(b*(l.clamp_min(0.)+.0015).rsqrt())@b.T
    eye=torch.eye(84,device=device,dtype=torch.double)
    slope=torch.linalg.solve(moments[:,:,:84]+.002*eye,moments[:,:,84:])
    return white.float(),slope.float()


class History(nn.Module):
    def __init__(self,mode,style,data):
        super().__init__()
        self.mode,self.style=mode,style
        self.scheme={"Ordinary":"Dense","Direct":"Dense","Contrast":"Global",
                     "Intensive":"Global","Full":"Free"}.get(style,style)
        self.deploy=style
        self.direct=style in ("Direct","WideDirect","Weighted","Intensive","SmallDirect")
        self.shared=style=="Shared"
        self.nosplit=style=="Together"
        self.without=style=="NoHistory"
        self.independent=style=="Independent"
        self.noeffect=style=="NoEffect"
        self.reverse=style=="Reverse"
        self.nonlinear=style=="Nonlinear"
        self.coef={"Driven":1.,"Only":1.,"Small":.38,"Wide":.68,"Add":.27,
                   "Adjacent":.82,"Shape":.78}.get(style,.64)
        self.sign=style!="Even"
        self.joint=style not in ("Linear","Only")
        self.innovation=style not in ("Raw","Ordinary")
        num={"Wide":512,"WaveWide":512,"WideDirect":512,"Narrow":256,"SmallDirect":256}.get(style,384)
        depth={"Shallow":3,"Deep":5}.get(style,4)
        idx,undo,station=maps(mode)
        white,slope=regression(mode,data)
        inverse,ld=F.priors(data)
        buffers=dict(index=idx,undo=undo,station=station.astype("f4"),present=(idx!=75).astype("f4"),
                     core=I.CORE.astype(np.int64),flip=np.array([0.,0.,1.,1.],dtype="f4").reshape(1,4,1))
        for k,v in buffers.items():self.register_buffer(k,torch.from_numpy(v))
        for k,v in (("white",white),("slope",slope),("inverse",inverse),("ld",ld)):
            self.register_buffer(k,v)
        self.trunk=nn.Sequential(nn.Linear(256,num),*(C.Unit(num)for _ in range(depth)),nn.LayerNorm(num))
        self.probe=nn.Sequential(nn.Linear(num+64,192),nn.SiLU(),nn.Linear(192,6))
        rank=1024 if num==512 else (512 if num==256 else 768)
        if self.direct:
            self.decode=nn.Sequential(nn.Linear(num,rank),nn.SiLU(),nn.Linear(rank,160))
        else:
            self.carry=nn.Linear(168,rank,bias=False)
            self.gain=nn.Linear(num,rank)
            self.send=nn.Linear(rank,160,bias=False)
            if self.joint:
                self.directout=nn.Linear(num,160,bias=False)
            if self.shared:
                self.context=nn.Linear(num,rank,bias=False)
        self.register_buffer("scale",torch.tensor(.0015))

    def codes(self,x):
        a,g=F.canonical(x)
        evidence=F.angular(a,self.inverse,self.ld)
        u=torch.sigmoid(.23*(evidence[:,1:]-evidence[:,:1]))
        f=1.-2.*self.flip*u[:,None] if self.sign else (1.+0.*self.flip).expand(len(x),4,1)
        v=O.project(a,self.index)*f
        b=v@self.white
        rate=(a[:,:8]-a[:,8:16]).square().mean(1,keepdim=True).add(.00004).sqrt()
        norms=torch.cat((u,rate,rate.log(),(a[:,8:16]*a[:,:8]).mean(1,keepdim=True)),1)
        z=torch.cat((v,b,self.present.expand(len(x),-1,-1),norms[:,None].expand(-1,4,-1)),2)
        return z,f,g,rate,u

    def train_read(self,x):
        z,f,g,rate,u=self.codes(x)
        h=self.trunk(z)
        if self.direct:
            decoded=self.decode(h)
        else:
            v=z[:,:,:84]
            b=z[:,:,84:168]
            if self.reverse:b=b.flip(-1)
            local=v@self.station
            trend=v-local
            if self.without:trend=trend*0.
            if self.nosplit:trend=v
            parts=torch.cat((b,trend/rate[:,None].clamp_min(.10)),2)
            path=self.carry(parts)
            if self.nonlinear:path=torch.tanh(path)
            gate=self.gain(h)
            if self.shared:gate=gate+self.context(h.mean(1,keepdim=True))
            amp=gate if self.independent else gate.tanh()
            if self.style=="Linear":amp=amp*0.+1.
            act=self.send(path*amp)
            part=self.directout(h) if self.joint else 0.
            mu=v@self.slope[0]
            effect=v@self.slope[1]
            weight=0. if self.noeffect else .16
            init=mu+weight*(effect-mu)
            if self.style=="Blank":init=init*0.
            decoded=init+self.coef*act+(1.-self.coef*.72)*part
        views=decoded.gather(2,self.undo[None].expand(len(x),-1,-1))*f
        mult=g*40.
        if self.innovation:
            mult=mult*((.32+.68*rate/.53).clamp(.18,2.15))
        p=views.mean(1)
        r=views.detach().index_select(-1,self.core)
        s=r.mean(1)
        q=self.probe(torch.cat([h.detach().mean(1),s,s.abs(),(r-s[:,None]).square().mean(1),
                                r.amax(1)-r.amin(1)],1))
        return p*mult,torch.cat((q,(views*mult[:,None]).flatten(1)),1)

    def forward(self,x):
        return self.train_read(x)


def loss(p,y,q,net):
    return O.loss(p,y,q,net)


def build(mode,kind,data=None):
    return History(mode,kind.split(".")[-1],data),loss
