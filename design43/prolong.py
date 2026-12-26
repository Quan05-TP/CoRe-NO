"""An interior response anchored by the old time-space operator.

Every anchor depends on the prefix alone. A real, requested reading
can update the interior forecast by a signed response to its residual.
Constructing a reference value never reads that site at the current time.
"""
import numpy as np
import torch
from torch import nn
from span41 import order as O
from . import reference as V, aperture as A, blocks as B,innovation as I


def extrapolate():
    # Design columns are the latest 3 readings of the 8 omitted sites.
    _,p,c,ref=A.layout()
    index={tuple(t):i for i,t in enumerate(p)}
    lag=np.array([[index[i,j,t]for i,j,_ in c[:8]]for t in (-1,-2,-3)])
    assert np.array_equal(ref[:8],lag[0])
    return torch.as_tensor(lag,dtype=torch.long)


def fill(prefix,lag,kind):
    v=prefix.index_select(1,lag.flatten())
    a,b,c=v.chunk(3,1)
    if kind=="Copy":return a
    d1=a-b
    d2=b-c
    rate=A.rms(d1)
    d3=d1-d2
    curve=A.rms(d3)
    # Taper the polynomial continuation for decorrelated increments.
    weight=rate.square()/(rate.square()+curve.square()+1.e-30)
    return a+weight*(d1+.6*weight*d3)


def make_bank(train,lag,kind):
    x=train[:,:67]
    a=torch.cat([x,fill(x,lag.to(x.device),kind)],1)
    # The bank is for the whitening operator only.
    return V.bank(a)


class Anchor(O.Order):
    def __init__(self,train,kind="Predict",size=384):
        lag=extrapolate()
        super().__init__("OrderDense",None if train is None else make_bank(train,lag,kind),width=size,rank=size)
        self.register_buffer("lag",lag)
        self.register_buffer("restore",torch.tensor(V.ordering(),dtype=torch.long))
        self.fill=kind
        self.width=size

    def construct(self,x):
        extend=fill(x,self.lag,self.fill)
        return torch.cat([x,extend],1).index_select(1,self.restore),extend

    def forward(self,x):
        data,estimate=self.construct(x)
        f,_,sign,t=self.enc(data)
        ev,z=O.lift(f,self.moments,self.kind)
        r,l=self.obs(z).chunk(2,-1)
        h=self.trunk(self.scale(ev)+1.56*(r.tanh()*l.tanh()))
        c,b=self.source(z).chunk(2,-1)
        a,d,j=self.poles(h).chunk(3,-1)
        init=c*(a+.24)
        middle=init+.54*(d*self.route(init))
        final=middle+.38*self.cross(middle)*a
        strip=self.response(final)@self.basis.T+.58*self.loose((j+.17)*b)
        out=(strip.gather(2,self.enc.undo[None].expand(len(h),-1,-1))*sign).mean(1)
        return out.index_select(1,self.core)*t,estimate,final,h


class Prolong(I.Innovation):
    def __init__(self,train=None,width=384,d=64,kind="Prolong"):
        super().__init__(w=192,d=d,kind=kind,depth=2)
        for k in ("input","level","shared","gate","direct","state","even","layer",
                  "value","convex","rescale","extra"):
            delattr(self,k)
        self.anchor=Anchor(train,kind,width)
        self.guide=nn.Linear(width*4,d,bias=False)
        self.supervise=nn.Linear(width*4,d)
        self.pre=nn.LayerNorm(d)
        self.spatial=nn.Linear(16,d,bias=False)
        self.directional=nn.Linear(d,d,bias=False)
        self.transmit=nn.Linear(d,d,bias=False)
        self.sense=nn.Linear(d,d,bias=False)
        self.register_buffer("lagref",self.anchor.lag[0])

    def references(self,x):
        return torch.cat([fill(x,self.anchor.lag,self.kind),x.index_select(1,self.enc.index[8:])],1)

    def start(self,x):
        _,_,unit,ref,den=self.enc(x)
        mean,pred,z,h=self.anchor(x)
        m=mean/unit
        r=torch.cat([pred,ref[:,8:]],1)
        a=self.guide(z.flatten(1))+.5*self.spatial(m)
        b=self.pre(self.supervise(h.flatten(1)))
        return (m,a,b),(unit,r,den)

    def readout(self,q,unit,ids,raw):
        m,z,h=q
        _,r,den=unit
        j=self.loc[ids]
        b=torch.arange(len(m),device=j.device)[:,None,None]
        x=(raw-r[b,j])/den[b,j]
        v=torch.cat([x/(.07+x.square().mean(2,keepdim=True)).sqrt(),x.clamp(-5.,5.)*.45],-1)
        u=(v.unsqueeze(2)@self.read[ids]).squeeze(2)
        r1,r2=self.contrast(u).chunk(2,-1)
        odd=u.tanh()*self.sense(z)[:,None].tanh()
        ev=self.square(odd)+r1.tanh()*r2.tanh()
        code=h[:,None]+.4*self.block(ids)
        step=self.evolve(torch.cat([ev,code],-1))
        phase=self.directional(r1)*self.transmit(r2)
        moved=self.flow(u)*(.2+step)+self.step*self.merge(z[:,None])*self.direction(ev+.35*phase)
        change=self.update(moved)
        scale=u.square().mean(2,keepdim=True).clamp(0.,1.)
        z1=z[:,None]+self.memory(moved)+.42*u
        h1=h[:,None]+self.data(ev)+scale*self.norm(step)
        return m[:,None]+change,z1,h1


def run(base,name,steps=5120,batch=128,lr=.0013,seed=43537,device="cuda",**kw):
    from . import pilot as J,waves as W
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    train=V.data(base,device)
    net=Prolong(train,**kw).to(device)
    x,m=W.load(base/"physics",1)
    print(net.n,net.loc.unique().numel(),sum(p.numel()for p in net.parameters()),flush=True)
    def screen(a,k):
        modes=("Block","Original","Open")if k<steps else ("Block","Original","Uniform","Open","Inner","Spread")
        B.evaluate(a,x,m,modes)
    J.fit(net,train,steps=steps,batch=batch,lr=lr,every=1024,callback=screen,save=base/(name+".pt"))
