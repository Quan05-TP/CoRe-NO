"""Extra baselines and resource controls for the two budgets.

All nets consume the very same ordered set of observed scalar values.
They are implementations for the strip problem. Neither a full field
nor a teacher-forced state is provided at deployment.
"""
import numpy as np
import torch
from torch import nn
from . import reader as R
O,T,P,C,B=R.O,R.T,R.P,R.C,R.B

NAMES=("Recurrent","Cross","Projected","Direct","Symmetric","Unweighted","Intensive",
       "SymEven","SymNeutral","SymWide","SymRaw","SymRelative","SymMetric","SymCore")


class Recurrent(nn.Module):
    """Shallow recurrent decoder. Explicit LSTM to allow replay."""
    def __init__(self,mode,d=256):
        super().__init__()
        a=B.temporal(mode)
        self.register_buffer("core",torch.from_numpy(P.I.CORE.copy()))
        self.register_buffer("map",torch.tensor(a.reshape(75,-1)))
        self.register_buffer("mask",torch.tensor(a.sum(0)))
        self.inside=nn.Linear(68,4*d)
        self.carry=nn.Linear(d,4*d,bias=False)
        self.out=nn.Sequential(nn.Linear(d,768),nn.GELU(),nn.Linear(768,768),
                               nn.GELU(),nn.Linear(768,160))
        self.probe=nn.Sequential(nn.Linear(d+32,224),nn.SiLU(),nn.Linear(224,6))

    def forward(self,x):
        mu=x.mean(1,keepdim=True)
        v=x-mu
        dt=x[:,:8]-x[:,8:16]
        sd=(v.square().mean(1,keepdim=True)+.000025).sqrt()
        r=(dt.square().mean(1,keepdim=True)+1.e-6).sqrt()
        level=torch.cat((mu*2.,torch.tanh(8.*mu-2.),torch.log(sd*20.),torch.log(r/sd)),1)
        mask=self.mask.expand(len(x),-1,-1)
        a=((v/sd)@self.map).view_as(mask)
        z=self.inside(torch.cat((a,mask,level[:,None].expand(-1,13,-1)),2))
        h=torch.zeros_like(z[:,0,:z.shape[2]//4])
        c=h
        for y in z.unbind(1):
            i,f,g,o=(self.carry(h)+y).chunk(4,1)
            c=f.add(1.).sigmoid()*c+i.sigmoid()*g.tanh()
            h=o.sigmoid()*c.tanh()
        p=self.out(h)
        u=p.detach().index_select(1,self.core)
        return p,self.probe(torch.cat([h.detach(),u,u.abs()],1))


def locate(t):
    a=np.stack([(t[:,0]-9.5)/10.,(t[:,1]-9.5)/10.,t[:,2]/12.],1)
    phase=(np.pi*a[...,None]*np.array([1,2,3,4,6,8,12,16])).reshape(len(t),-1)
    return torch.tensor(np.column_stack([a,np.sin(phase),np.cos(phase)]),dtype=torch.float32)


class Cross(nn.Module):
    """Cross-attend to irregular space-time tokens and query the strip.

    Shared positional queries are projected once per call. The latent
    bottleneck has no knowledge of the layout beyond the input tokens.
    """
    def __init__(self,mode,d=64,size=16):
        super().__init__()
        self.register_buffer("core",torch.from_numpy(P.I.CORE.copy()))
        a=B.positions(mode)
        b=np.indices((4,4,10)).reshape(3,-1)
        # Time labels denote endpoints of increments at -1, 0, +1, +2.
        g=np.column_stack((b[1]+8,b[2]+5,b[0]-1))
        self.register_buffer("coord",locate(a))
        self.register_buffer("dest",locate(g))
        self.slots=nn.Parameter(torch.randn(size,d)*.25)
        self.kv=nn.Sequential(nn.Linear(56,96),nn.SiLU(),nn.Linear(96,2*d))
        self.encode=nn.Sequential(nn.Linear(d,d),*(B.Attention(d,4)for _ in range(2)),nn.LayerNorm(d))
        self.read=nn.Sequential(nn.Linear(51,d),nn.SiLU(),nn.Linear(d,d))
        self.send=nn.Linear(d,2*d)
        self.returned=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,1))
        self.probe=nn.Sequential(nn.Linear(d+32,224),nn.SiLU(),nn.Linear(224,6))

    @staticmethod
    def listen(q,kv):
        n,m,b=kv.shape
        dim=b//8
        k,v=kv.reshape(n,m,2,4,dim).permute(2,0,3,1,4).unbind(0)
        query=q.reshape(-1,4,dim).transpose(0,1)
        w=(query@k.transpose(-1,-2)/dim**.5).softmax(-1)
        return (w@v).transpose(1,2).reshape(n,-1,dim*4)

    def forward(self,x):
        mu=x.mean(1,keepdim=True)
        r=x-mu
        s=(r.square().mean(1,keepdim=True)+.000025).sqrt()
        t=((x[:,:8]-x[:,8:16]).square().mean(1,keepdim=True)+.000001).sqrt()
        info=torch.cat((mu*2.,(8.*mu-2.).tanh(),torch.log(20.*s),torch.log(t/s)),1)
        a=torch.cat([(r/s)[:,:,None],info[:,None].expand(-1,75,-1),
                     self.coord[None].expand(len(x),-1,-1)],2)
        h=self.encode(self.listen(self.slots,self.kv(a))+self.slots)
        v=self.listen(self.read(self.dest),self.send(h))
        p=self.returned(v).squeeze(-1)
        u=p.detach().index_select(1,self.core)
        return p,self.probe(torch.cat((h.detach().mean(1),u,u.abs()),1))


class Direct(T.Reader):
    def __init__(self,mode,white):
        super().__init__(mode,white)
        self.decode[-1]=nn.Linear(1024,160)

    def project(self,h):
        return h@self.analysis.T if self.scheme=="Projected"else h


def direct_objective(p,y,q,model):
    # Same loss as Transit.Direct without the discarded predecessor.
    net=model.net
    core=net.core
    base=C.objective(p,y,q[:,:6],net,pair=False)
    def power(x,c):
        return T.difference(x,c).square().mean((1,3))
    s=power(p-y,core)/power(y,core).clamp_min(.0001)
    t=power(p-y,None)/power(y,None).clamp_min(.0002)
    j=(s[:,1:]+.25*t[:,1:]).mean()
    d=C.contrast(p-y).square().mean(2)
    return base+.13*j+.065*(d[:,1:]+.0001).sqrt().mean()


class Mirror(O.Atlas):
    """A direct response with output transport only by reflections."""
    def __init__(self,kind,mode,w):
        wide=kind=="SymWide"
        d=512 if wide else 384
        super().__init__(kind,mode,w,d)
        self.out=nn.Sequential(nn.Linear(d,1024 if wide else 768),nn.SiLU(),
                               nn.Linear(1024 if wide else 768,160))
        del self.packet,self.analysis
        self.scheme={"Unweighted":"Dense","Intensive":"Global","SymEven":"Even",
                     "SymNeutral":"Raw","SymRaw":"NoGain"}.get(kind,kind)

    def decode(self,h):
        return h.flatten(0,1)


def absolute(p,y,q,net):
    return C.objective(p,y,q[:,:6],net,pair=True,coefficient=.15)


def build(mode,kind,data):
    empty=data is None
    if kind in ("Recurrent","Cross"):
        return (Recurrent if kind=="Recurrent"else Cross)(mode),absolute
    if kind in ("Direct","Projected"):
        w=torch.zeros(75,75)if empty else T.whiten(data)
        return R.Input(Direct(kind,w),T.prepare),direct_objective
    if kind in NAMES:
        w=torch.zeros(84,84)if empty else O.design(data,mode)
        m=Mirror(kind,mode,w)
        if kind=="SymRelative":
            return m,absolute
        if kind=="SymMetric":
            def objective(p,y,q,net):
                return O.loss(p,y,q,net)+.48*((p-y).square().mean(1)+.001).sqrt().mean()
            return m,objective
        if kind=="SymCore":
            def objective(p,y,q,net):
                e=(p-y).index_select(1,net.core)
                return O.loss(p,y,q,net)+.16*e.square().mean()
            return m,objective
        return m,O.loss
    raise ValueError(kind)

def check(mode,kinds,builder=build):
    torch.manual_seed(419103)
    rows=[torch.randn(11,4,235)*.03 for _ in range(3)]
    rows[-1][:,:,:75]+=.5
    z=torch.cat(rows).flatten(0,1)
    x,y=z[:,:75],40.*z[:,75:]
    for k in kinds:
        net,f=builder(mode,k,rows)
        a,b=net(x)
        out=f(a,y,b,net)
        out.backward()
        assert a.shape==y.shape and b.shape[0]==len(x)and torch.isfinite(out)
        for key,p in net.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(),(k,key)
        m,_=builder(mode,k,None)
        m.load_state_dict(net.state_dict(),strict=True)
        with torch.no_grad():
            for i in (slice(None,1),torch.arange(len(x)-1,-1,-1)):
                u,v=m(x[i])
                torch.testing.assert_close(u,a[i],atol=3.e-5,rtol=2.e-5)
                torch.testing.assert_close(v[:,:6],b[i,:6],atol=3.e-5,rtol=2.e-5)
        print(mode,k,sum(p.numel()for p in net.parameters()),float(out))


if __name__=="__main__":
    torch.set_num_threads(1)
    for m in P.I.MODES[:2]:
        check(m,NAMES)
