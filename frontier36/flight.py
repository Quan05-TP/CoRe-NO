"""Anchored propagating increment dictionary and observation projection.

Both the future hidden increments and the newly observed increments
are evaluations of the *same* traveling modes. The measurement lift
is the adjoint of that evaluation under a positive modal metric. No
separately learned map to the missing grid is used by Flight.
"""
import math
import torch
from torch import nn
from . import aperture as A,branch as B
from relay35 import chain,jets
from reach33 import innovation as I
from continuum25 import channels as C


PILOT=("Flight","FlightReverse","FlightFixed","FlightSlow","FlightThree",
       "FlightIso","FlightPrior","FlightDiffuse","FlightLocal","FlightWide",
       "FlightStatic","FlightLoose")
TYPES=PILOT+("FlightStep","FlightPlain","FlightGram","FlightTwo")


def sites():
    g=torch.as_tensor(A.grid(chain.MODE),dtype=torch.float32)
    o=g.index_select(0,torch.as_tensor(I.geometry()["probe"][0]))
    assert torch.all(o[:,2]==0)
    return torch.cat((o,g[75:235]),0)


def init(n):
    # Start at long and short scales, including nearly transverse paths.
    u=torch.quasirandom.SobolEngine(5,scramble=True,seed=19366).draw(n)
    return torch.logit(.035+.93*u)


class Reader(chain.Reader):
    def __init__(self,k,data=None,width=None,rank=None):
        assert k in TYPES
        w=width or (512 if k=="FlightWide"else 384)
        n=rank or (256 if k=="FlightWide"else 160)
        super().__init__("Cues",None,w)
        del self.out
        self.kind=k
        self.enc=I.Encode(data,False)
        self.register_buffer("jet",jets.derivative())
        self.register_buffer("pool",jets.pooling())
        self.register_buffer("nodes",sites())
        self.register_buffer("side",torch.arange(n)%2*2.-1.)
        self.proj=nn.Linear(121,w,bias=False)
        self.n=n
        self.freq=nn.Parameter(init(n),requires_grad=k!="FlightFixed")
        self.body=nn.Sequential(*list(self.body.children())[:-1],C.Unit(w),nn.LayerNorm(w))
        self.a=nn.Sequential(nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,2*n))
        self.metric=nn.Linear(w,2*n)
        self.steps=3 if k=="FlightThree"else 1 if k=="FlightStep"else 2
        self.rate=nn.Linear(w,self.steps)
        self.frozen_flip=False
        self.frozen_delay=0.
        if k=="FlightLoose":self.free=nn.Parameter(torch.randn(160,2*n)/math.sqrt(n))
        if k=="FlightGram":self.low=nn.Linear(w,4*n)

    def kernel(self):
        # For a mode anchored on either outer face, d is inward
        # distance. The temporal sign is fixed, normal wavenumber
        # positive, time zero always at the reveal. Thus reversing
        # omega cannot change the measurement operator at time zero.
        x,y,t=self.nodes.T.unbind(0)
        x,y,t=x[:,None],y[:,None],t[:,None]
        a,b,c,e,f=self.freq.sigmoid().unbind(1)
        d=5.5+self.side*y
        kx=2.8*(2.*a-1.)
        ky=.025+2.81*b.square()
        omega=.025+2.92*c.square()
        if self.kind=="FlightSlow":omega=omega*.33
        if self.kind=="FlightStatic":omega=0.*omega
        if self.kind=="FlightDiffuse":omega=omega/(1.6+ky+kx.abs())
        if (self.kind=="FlightReverse")!=self.frozen_flip:omega=-omega
        theta=x*kx+d*ky-t*omega
        if self.frozen_delay:theta=theta+self.frozen_delay*(t>0)*omega
        decay=.009+.38*e.square()
        if self.kind=="FlightLocal":decay=decay+.15
        if self.kind=="FlightPlain":decay=decay*0.
        weight=(-decay*d-.13*f.square()*t.abs()).exp()/math.sqrt(self.n)
        wave=torch.cat((weight*theta.cos(),weight*theta.sin()),1)
        H,C=wave[:8],wave[8:]
        if self.kind=="FlightLoose":C=self.free
        return H,C

    def parameters_before_reveal(self,x):
        f,obs,sign,t=self.enc(x)
        a,b=(f[...,84:168]@self.basis).chunk(2,-1)
        a,b=a.index_select(-1,self.pair),b.index_select(-1,self.pair)
        r,s=chain.cross(a,b)
        jet=jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        lag=torch.cat((r,s,.27*a),-1).clamp(-3.,3.)
        h=self.body(self.read(f)+.6*self.extra(lag)+.42*self.proj(jet))
        H,C=self.kernel()
        coeff=self.a(h)
        m=.025+nn.functional.softplus(self.metric(h))
        if self.kind=="FlightIso":m=m*0.+1.
        rate=.04+.96*self.rate(h).sigmoid()
        if self.kind=="FlightPrior":rate=rate*0.
        return h,coeff@H.T,coeff,m,rate,H,C,sign,t,obs

    def project(self,h,mean,coeff,m,rate,H,C,sign,t,obs):
        # Line search on measured error only. The step never uses a
        # label or a learned hidden target. A zero mismatch is fixed.
        u=obs-mean
        z=torch.zeros_like(coeff)
        if self.kind=="FlightGram":
            L=self.low(h).unflatten(-1,(2,-1))/math.sqrt(self.n)
        for j in range(self.steps):
            v=u@H
            g=v*m
            if self.kind=="FlightGram":
                g=g+(L*(L*v.unsqueeze(2)).sum(-1,True)).sum(2)
            d=g@H.T
            num=(v*g).sum(-1,True)
            den=d.square().sum(-1,True)+.003*num+1.e-9
            step=(num/den)*rate[:,:,j:j+1]
            z=z+step*g
            u=u-step*d
        return coeff@C.T,z@C.T,u

    def forward(self,x):
        info=self.parameters_before_reveal(x)
        h,mean,coeff,m,rate,H,C,sign,t,obs=info
        base,update,res=self.project(*info)
        def align(a):return B.align(a,self.enc.undo,sign)*(40.*t[:,None])
        p=align(base+update)
        return p.mean(1),(40.*t,align(base).mean(1),p,mean-obs,res,coeff)


def loss(p,y,q,net):
    scale,prior,views,obs,res,coeff=q
    f=lambda a:a.index_select(-1,net.core)
    rms=I.rms
    risk=rms(f(p-y),.00002)+.28*rms(p-y,.00004)+.28*rms(f(prior-y),.00002)
    risk=risk+.10*rms(views-y[:,None],.0001).mean(1)
    cost=.6*(.01+rms(y)).rsqrt().clamp(.25,5.)+.4/scale.clamp_min(.05)
    return (cost*risk).mean()+.095*rms(obs,1.e-5).mean()+.012*rms(res,1.e-5).mean()+.0002*coeff.square().mean()


def check():
    from relay35 import source
    torch.set_num_threads(1)
    torch.manual_seed(369518)
    bank=source.make(None,None,None,None,"cpu",True)
    z=torch.cat([u[:2].flatten(0,1)for u in bank])
    x,y=z[:,:75],z[:,75:]*40.
    for k in TYPES:
        m=Reader(k,bank,64,21)
        p,q=m(x)
        obj=loss(p,y,q,m)
        obj.backward()
        assert torch.isfinite(obj)
        for name,v in m.named_parameters():
            if v.requires_grad:assert v.grad is not None and torch.isfinite(v.grad).all(),(k,name)
        with torch.no_grad():
            a=m.parameters_before_reveal(x)
            x1=x.clone()
            x1[:,m.enc.probe[0]]+=.04
            b=m.parameters_before_reveal(x1)
            for j in range(len(a)-1):
                torch.testing.assert_close(a[j],b[j],atol=0.,rtol=0.)
            early,change,res=m.project(*a[:9],a[1])
            assert change.abs().max()==0. and res.abs().max()==0.
            assert (I.rms(q[4])<=I.rms(q[3])+1.e-5).all()
            m.frozen_flip=True
            b=m.parameters_before_reveal(x)
            for j in range(len(a)):
                if j!=6:torch.testing.assert_close(a[j],b[j],atol=0.,rtol=0.)
            if k not in ("FlightStatic","FlightLoose"):
                assert not torch.allclose(a[6],b[6])
            model=Reader(k,None,64,21)
            model.load_state_dict(m.state_dict(),strict=True)
            torch.testing.assert_close(model(x[:1])[0],p[:1],atol=1.e-5,rtol=.0003)
    print("flight passes",len(TYPES))
