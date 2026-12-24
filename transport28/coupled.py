"""A conditional response constrained by the same covariance as its error.

Trained once on paired physical trajectories. In an orthonormal frame,
let L=I-T be the ordered conditional precision factor (up to scale).
The predictor is m = L^{-1} r with an explicit innovation source r,
where innovation sources are regularized against a source estimate.
Mean and uncertainty can be subjected to the same edge operation.
"""
import torch
from torch import nn
from . import affine as F
A,C,O,M,V=F.A,F.C,F.O,F.M,F.V


def solve(net,w,r):
    # Sparse forward substitution, four small updates, never observe
    # a true parent. r has 32 real coefficients per physical depth.
    k=net.edges
    v=w.index_select(1,k.right).reshape(-1,128,6)*k.sgn
    left=k.left.view(4,192)
    z=r[:,:32]
    for i in range(4):
        p=z.index_select(1,left[i]).view(-1,32,6)
        y=(v[:,32*i:32*(i+1)]*p).sum(2)
        z=torch.cat([z,r[:,32*(i+1):32*(i+2)]+y],1)
    return z


class Joint(F.Model):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        self.kind=name
        scheme={"NoPhase":"NoPhase","NoBand":"NoBand","Wrong":"Alternate","Chain":"One"}.get(name)
        if scheme:
            q=A.F.routes(scheme)
            self.edges.left=torch.tensor(q[0],dtype=torch.long).flatten()
            self.edges.right=torch.tensor(q[1],dtype=torch.long).flatten()
            self.edges.sgn=torch.as_tensor(q[2],dtype=torch.float32)
        if name=="Large":
            self.read.insert(4,C.Unit(384))
        if name=="Thin":
            self.read=nn.Sequential(nn.Linear(424,320),*(C.Unit(320) for _ in range(3)),
                                    nn.LayerNorm(320),nn.Linear(320,384))
        self.cutoff={"Quiet":.32,"Sharp":1.8,"Soft":.64}.get(name,1.18)
        self.coeff=.43
        if name=="More":
            self.coeff=.72

    def details(self,x):
        u,mult=self.standard(x)
        v,g,h=self.extract(u)
        w=self.edges(h[:,0])
        w=self.cutoff*(w/self.cutoff).tanh()
        if self.kind=="Flat":
            w=w*0.
        l,s=self.spectral(h[:,0])
        t=super(F.Model,self).bridge(u)
        local=.55*self.synchronous(u).mean(1).repeat(1,4)
        avg=v.mean(1)
        r=avg@self.chart.T
        edge=w.detach() if self.kind=="Frozen" else w
        if self.kind=="Separate":
            forecast=avg
        elif self.kind=="First":
            forecast=avg+nn.functional.pad(self.edges.apply_edges(edge,r),(32,0))@self.chart
        else:
            forecast=solve(self,edge,r)@self.chart
        views=v+(forecast-avg)[:,None]
        p=t*forecast+(1.-t)*local
        roi=lambda z:z.detach().index_select(-1,self.core)
        spread=(roi(v)-roi(avg)[:,None]).square().mean(1)
        powr=((s.square()*l.detach().exp())@self.spatial)*g.square()
        logits=self.probe(torch.cat([h.mean(1).detach(),roi(p),roi(p).abs(),spread,roi(forecast),
                                      roi(local),roi(powr.log1p())],1))
        return (p*mult,logits,forecast*mult,views*mult[:,None],w,l,
                (g*mult).clamp_min(1.e-7),t,local*mult)

    def variants(self,x):
        p,q,m,v,w,l,g,t,local=self.details(x)
        spectral=m@self.chart.T
        r=spectral-nn.functional.pad(self.edges.apply_edges(w,spectral),(32,0))
        return {"base":m,"local":local,"prior":t*(r@self.chart)+(1.-t)*local}


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Joint(name,mode,w,d,data),A.objective
