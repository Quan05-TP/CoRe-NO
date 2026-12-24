"""Signed joint second moments of the source response.

Use a pair of measurement covariances to estimate the observable
directions. One conditions on current levels, the other on the
co-located increments. Every observation of a quartet keeps equal
marginal weight regardless of the group.
"""
import torch
from torch import nn
from . import affine as F
A,C,O,M,V=F.A,F.C,F.O,F.M,F.V


@torch.no_grad()
def populate(mode,data):
    if data is None:
        return torch.zeros(3,4,75,235)
    results=[]
    for d in data:
        gram=torch.zeros((4,75,235),device=d.device,dtype=torch.double)
        n=0
        for raw in d[:65536].split(2048):
            # One common normalization per start keeps within-start contrasts linear.
            x,y=raw[:,:,:75],raw[:,:,75:]
            a=x-x.mean(2,keepdim=True)
            r=a.square().mean((1,2),keepdim=True).clamp_min(2.e-5).rsqrt()
            pair=torch.cat((a*r,y*r),2)
            v=C.contrast(pair.flatten(0,1)).transpose(0,1).double()
            gram+=v[:,:,:75].transpose(1,2)@v
            n+=len(raw)
        results.append(gram/n)
    return torch.stack(results).float()


@torch.no_grad()
def model(moment,w=.15,ridge=.003):
    # Four modes. Estimate the gain from a mixture of unpaired projected
    # risk and the three relative signed risks. Use total risk for routing.
    eye=torch.eye(75,device=moment.device,dtype=moment.dtype)
    power=moment[:,:,:,:75].diagonal(dim1=-2,dim2=-1).mean(-1)
    choice=power[:,:1]/power.clamp_min(1.e-6)
    z=(moment*(1.+w*choice).unsqueeze(2).unsqueeze(3)).sum(1)
    gram=z[:,:,:75]
    output=torch.linalg.solve(gram+ridge*eye,z[:,:,75:])
    hist=moment.sum(1)[:,:,:75]+ridge*eye
    return torch.linalg.inv(hist),torch.logdet(hist),output


class Forecast(F.Model):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        m=populate(mode,data)
        inv,det,reg=model(m.double(),w={"Marginal":0.,"Contrast":1.}.get(name,.15))
        self.register_buffer("precision",inv.float().transpose(0,1).reshape(75,-1))
        self.register_buffer("volume",det.float())
        self.register_buffer("operator",reg.float().transpose(0,1).reshape(75,-1))
        self.register_buffer("angular",reg.float().transpose(0,1).reshape(75,-1)@self.spacetime())
        self.embed=nn.Linear(160,384,bias=False)
        self.innovation=nn.Linear(384,160)
        if name=="Deep":
            self.read.insert(5,C.Unit(384))

    def spacetime(self):
        return torch.block_diag(*([self.chart.T]*3)).to(self.operator.device)

    def evidence(self,a):
        v=(a@self.precision).reshape(-1,3,75)
        z=(v*a[:,None]).sum(2).clamp_min(1.e-5)
        p=-.5*(self.volume+74.*z.log())
        return torch.softmax(.15*p,1)[:,None]

    def details(self,x):
        a,r=F.canonical(x)
        ev=self.evidence(a)
        p=ev[:,:,2]
        u=.075*a+.5*p
        v,g,h=self.extract(u)
        mult=r/.075
        amp=(g*mult).clamp_min(1.e-6)
        t=self.bridge(x)
        local=.55*self.synchronous(u).mean(1).repeat(1,4)*mult
        # Regression in a temporal and transverse basis. Correct a
        # physically anchored forecast under the single-trace context.
        q=((a@self.angular).view(-1,3,160)*ev.transpose(1,2)).sum(1)
        base=(q@self.chart)*40.*r
        z=q*40.*r/amp
        edge=self.edges(h[:,0])
        l,scale=self.spectral(h[:,0])
        view=v*mult[:,None]
        update=nn.functional.pad(self.edges.apply_edges(edge,z),(32,0))@self.chart*amp
        gain=.6
        if self.variant=="Free":
            gain=0.
        if self.variant=="Alone":
            gain=1.
        mean=view.mean(1)
        if self.variant=="Alone":
            mean=mean*0.
        if self.variant=="Evidence":
            gain=0.
        if self.variant=="Nonlinear":
            q0=h[:,0]
            q1=q0+self.embed(z)
            update=(self.out(q1)-self.out(q0))*amp
        if self.variant=="Signed":
            base=base+.75*update
        if self.variant in ("Angles","Nonlinear"):
            base=base+.5*update
        mean=mean+gain*base
        if self.variant=="Local":
            mean=view.mean(1)
        pred=t*mean+(1.-t)*local
        def roi(v):
            return v.detach().index_select(-1,self.core)
        spread=(roi(view)-roi(view.mean(1))[:,None]).square().mean(1)
        power=((scale.square()*l.detach().exp())@self.spatial)*amp.square()
        logits=self.probe(torch.cat([h.mean(1).detach(),roi(pred),roi(pred).abs(),spread,roi(mean),
                                       roi(local),roi(power.log1p())],1))
        return pred,logits,mean,view,edge,l,amp,t,local


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Forecast(name,mode,w,d,data),A.objective
