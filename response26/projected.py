"""Conditional response recovery in two source-defined observation metrics.

Use the *same* exterior function family for direct and exchanged
regression. Separate empirical within-start and across-start metrics
provide features of the observed motion and context. A residual target
directly conditions on the failure of an accurate field estimate.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import strong as A
from . import harmonic as V, sibling as S

C,O,I,T=V.C,V.O,V.I,V.T
KINDS=("Twin","TwinMean","TwinTarget","Early","Tail","Silent","Loud","Linear",
       "Zero","Split","Common","Responsive","Dual","Together","Mean",
       "Separate","Mix","Wrong","NoBand","NoPhase","Static","Partial",
       "Raw","Flat","Temperature","One","Independent","Scale","Free",
       "Cold","Deep","Motion","Norm","Cross","Simple","Matched","Label")


def moments(data,mode):
    # Full centered traces in the four reflected views. The source
    # quartet supplies two covariances per family to form an ordered
    # basis of change vs background. No sibling reaches prediction.
    device=data[0].device
    idx=torch.as_tensor(O.grid(mode)[0],device=device)
    out=[]
    for rows in data:
        pair=torch.zeros(2,84,84,dtype=torch.float64,device=device)
        count=0
        for a in rows[:65536].split(3072):
            u=a[:,:,:75].flatten(0,1).double()
            h,p,fast,s=O.centered(u)
            # Do not treat a sign flip of the group as a perturbation.
            y=O.project(h/s,idx).view(-1,4,4,84)
            c=y.mean(1,keepdim=True)
            q=(y-c).reshape(-1,84)
            b=c.reshape(-1,84)
            pair[0]+=4.*b.T@b
            pair[1]+=q.T@q
            count+=len(q)
        out.append(pair/count)
    a,b,d=torch.stack(out)
    def whiten(total):
        v,u=torch.linalg.eigh(total)
        return (u*(v.clamp_min(0.)+.003).rsqrt())@u.T
    # Use a common frame for pressures, allowing unknown media.
    # The two metrics are smoothly interpolated by a level cue only.
    def transform(pair):
        w=whiten(pair.sum(0))
        v,u=torch.linalg.eigh(w@pair[1]@w)
        # Interpolate positive contractions without indexing a
        # discontinuous eigenvector sign or choosing a rank.
        v=v.clamp(0.,1.)
        scale=v.mean().clamp_min(.0001)
        a=v/(v+scale)
        g=(u*a)@u.T
        return torch.stack((w,w@g,w-w@g))
    return torch.stack([transform(.5*(a+b)),transform(d)]).float()


class Model(A.Mirror):
    def __init__(self,mode,kind,w,m):
        super().__init__("Symmetric",mode,w)
        self.name=kind
        self.kind=kind
        self.rho={"Early":.45,"Tail":.97,"Label":.95}.get(kind,.875)
        self.register_buffer("swap",torch.tensor(S.exchange(),dtype=torch.float32))
        self.register_buffer("decomp",m)
        self.register_buffer("difference",torch.tensor(V.R.D(mode),dtype=torch.float32))
        self.twin=kind.startswith("Twin") or kind in ("Zero","Matched","Label")
        self.scalar=kind in ("Silent","Loud","Partial")
        self.basekind="Mean" if kind in ("Mean","TwinMean") else "Target"
        self.useparts=not self.twin
        self.extra=kind not in ("Mean","TwinMean","TwinTarget","Simple","Zero","Matched")
        if self.useparts:
            self.read[0]=nn.Linear(424,384)
        if self.extra or kind=="Matched":
            self.coder=nn.Sequential(nn.Linear(256 if self.twin else 424,224),
                                    C.Unit(224),C.Unit(224),nn.LayerNorm(224))
            self.residual=nn.Sequential(nn.Linear(224,512),nn.SiLU(),nn.Linear(512,160))
            self.context=nn.Linear(384,224,bias=False)
        else:
            self.context=None
        if self.extra and kind not in ("Twin","Linear","Flat","Free","Label","Separate"):
            self.chart=V.Path(224,kind)
        # Same success head and a separate signed-outcome head.
        self.signprobe=nn.Sequential(nn.Linear(384+48,192),nn.SiLU(),nn.Linear(192,3))

    def inputs(self,x):
        z,f,amp=self.coordinates(x)
        if not self.useparts:
            return z,z,amp,f
        d=z[:,:,:84]
        p=z[:,:,-4:-3]
        if self.kind=="Cold":
            p=p*0.
        def read(t):
            flat=t.reshape(-1,84)
            a,b=self.decomp.unbind(0)
            h=flat@a.permute(1,0,2).reshape(84,-1)
            u=flat@b.permute(1,0,2).reshape(84,-1)
            return ((1.-p)*h.view(len(x),4,-1)+p*u.view(len(x),4,-1)).chunk(3,2)
        total,res,common=read(d)
        k=self.kind
        if k=="Common":
            res=res*0.
        if k=="Responsive":
            common=common*0.
        if k=="Raw":
            common=common*0.
            res=res*0.
        if k=="Motion":
            v=x@self.difference
            vel=(v.square().mean(1,keepdim=True)+2.e-6).sqrt()
            res=O.project(v/vel,self.map)*f
        base=torch.cat([z,total,res],2)
        if k=="Split":
            base=torch.cat([z,common,common],2)
        aux=torch.cat([z,total,res],2)
        if k=="Common":
            base=torch.cat([z,total,common],2)
        return base,aux,amp,f

    def decode_views(self,v,f,g):
        a=torch.gather(v,2,self.restore[None].expand(len(v),-1,-1))
        return a*f*g[:,None]

    def response(self,x):
        z,b,amp,f=self.inputs(x)
        h=self.read(z)
        views=self.decode_views(self.out(h),f,amp)
        m=views.mean(1)
        if self.context is not None:
            u=h if self.name=="Together" else h.detach()
            add=self.coder(b)+.55*self.context(u)
            v=self.residual(add)
            if hasattr(self,"chart"):
                v=self.chart(v,add)
            corr=self.decode_views(v,f,amp).mean(1)
            if self.name=="Matched":
                views=views+self.decode_views(v,f,amp)
                m=views.mean(1)
                corr=corr*0.
        else:
            corr=m*0.
        a={"Silent":.25,"Loud":1.,"Partial":.66,"Together":1.}.get(self.name,.45)
        p=m+a*corr
        k=views.detach().index_select(2,self.core)
        y=p.detach().index_select(1,self.core)
        spread=(k-y[:,None]).square().mean(1)
        feat=torch.cat([h.detach().mean(1),y,y.abs(),spread],1)
        q=self.probe(feat)
        r=self.signprobe(feat)
        return p,q,r,m,corr,views

    def forward(self,x):
        p,q,r,m,corr,views=self.response(x)
        return p,torch.cat([q,r,m,corr,views.flatten(1)],1)

    def variants(self,x):
        p,q,r,m,g,v=self.response(x)
        return {"base":m,"half":m+.5*g,"double":m+g}

def objective(p,y,q,net):
    # Base estimates and sibling contrast estimates come from singleton
    # observations. Only the training target mixes residuals across rows.
    s,m,g,v=q.split((9,160,160,640),1)
    name=net.name
    c=net.core
    center=p if name=="Together" else m
    field=C.objective(center,y,s[:,:6],net,pair=False)
    z=net.name
    e=center-y
    def energy(u):
        return O.contrast(u).square().mean((1,3))
    def score(a,b):
        return energy(a)/energy(b).clamp_min(.00008 if a.shape[-1]==16 else .0002)
    obj=score(e[:,c],y[:,c])+.18*score(e,y)
    v=v.reshape(-1,4,160)
    aux=((v-y[:,None]).square().mean(2)+.005).sqrt().mean()
    direct=0. if net.basekind=="Mean" else .118
    if name in ("Simple","Deep"):
        direct=.31
    if name=="Scale":
        direct=.058
    field=field+.033*obj[:,0].mean()+direct*obj[:,1:].mean()+.13*aux
    a,b=C.contrast(p.detach()[:,c])[:,1:],C.contrast(y[:,c])[:,1:]
    ok=((a-b).square().mean(2)<b.square().mean(2))
    part=nn.functional.binary_cross_entropy_with_logits(
        s[:,6:].reshape(-1,4,3),ok[:,None].expand(-1,4,-1).float())
    field=field+.045*part
    if not net.extra:
        return field
    action=g.detach()*0. if name=="One" else g.detach()
    target=S.bellman(m.detach(),action,y,net.swap,net.rho,centered=True)
    if name=="Label":
        target=S.split(y,net.swap)
    if name=="Independent":
        target=target*0.
    r=S.loss(g-target,c,target,floor=.00016)
    a=0. if name in ("Cross",) else .14
    b=0. if name in ("Dual","Label","Independent") else .092
    if name=="Cross":
        b=.21
    return field+a*r+b*V.paired(m.detach()+g,y,c)


def build(mode,kind,data):
    kind=kind.split(".")[-1]
    if kind not in KINDS:
        raise ValueError(kind)
    if data is None:
        w=torch.zeros(84,84)
        m=torch.zeros(2,3,84,84)
    else:
        w=O.design(data,mode)
        m=moments(data,mode)
    return Model(mode,kind,w,m),objective


if __name__=="__main__":
    torch.set_num_threads(1)
    for mode in T.MODES:
        A.check(mode,KINDS,build)
