"""Predict directional moments on nested energy scales, choose by worst gain.

This gives a population lower bound only for the correct conditional
shell masses and directional means. Estimates on shifted systems need
separate validation. The radius-zero bin incurs the full price of
moving. No true scale is used by the solver at prediction.
"""
import torch
from torch import nn
from . import shell,chain,losses,gauge,jets

TYPES=("Floor","FloorTrim","FloorBig","FloorNative","FloorFlat","FloorSmall",
       "FloorSoft","FloorHead","FloorAux","FloorSample","FloorPlus","FloorSlow",
       "FloorPrior","FloorZero","FloorMean","FloorWide","FloorFast","FloorCold",
       "FloorTilt","FloorGauge","FloorBlind","FloorSmooth","FloorLite","FloorJoint")
PILOT=("Floor","FloorHead","FloorAux","FloorBig","FloorNative","FloorFlat",
       "FloorSmall","FloorSoft","FloorSample","FloorPlus","FloorSlow","FloorMean",
       "FloorZero","FloorWide","FloorFast","FloorCold","FloorTilt","FloorBlind",
       "FloorLite","FloorJoint")


def norm(a):
    return a.square().mean(-1,True).clamp_min(1.e-24).sqrt()


def problem(w,r,m,extra=0.):
    # m is normalized in the root mean square metric. r contains
    # strictly positive bin lower endpoints, w starts at bin zero.
    mu=m*r
    v=r.square()*(1.-m.square().mean(-1,keepdim=True)).clamp_min(0.)
    return w[:,:1]+extra,w[:,1:],mu,v


def score(w,r,m,a,extra=0.):
    atom,h,mu,v=problem(w,r,m,extra)
    loss=((a[:,None]-mu).square().mean(-1,True)+v).clamp_min(0.).sqrt()
    return (h*(r-loss)).sum(1)-atom[:,0]*norm(a)


def choose(w,r,m,steps=4,extra=0.):
    atom,h,mu,v=problem(w,r,m,extra)
    a=torch.zeros_like(m[:,:1])
    # Proximal reweighted mean. Keep the zero atom outside of the
    # quadratic surrogate so an abstention can be exact.
    for _ in range(steps):
        d2=(mu-a).square().mean(-1,keepdim=True)+v
        u=h*d2.clamp_min(1.e-16).rsqrt()
        vec=(u*mu).sum(1,True)
        a=(1.-atom/norm(vec)).clamp_min(0.)*vec/u.sum(1,True).clamp_min(1.e-16)
    return a[:,0]


class Reader(shell.Reader):
    def __init__(self,k,data=None,width=None):
        assert k in TYPES
        d=width or (512 if k in ("FloorBig","FloorHead","FloorJoint")
                    else 256 if k=="FloorSmall" else 384)
        super().__init__("ShellDirect",data,d)
        self.kind=k
        if k=="FloorNative":self.enc=chain.Lift(data,native=True)
        if k=="FloorGauge":self.enc=gauge.Invariants("ClockOdd",data)
        if k=="FloorWide":
            r=2.**torch.arange(-6.,3.1,.5)
        elif k=="FloorFlat":
            r=torch.tensor([.025,.15,.40,.8,1.35,2.2])
        elif k=="FloorLite":r=torch.tensor([.085,.36,.87])
        else:r=2.**torch.arange(-4.,2.6,.75)
        self.it=1 if k=="FloorFast" else 8 if k=="FloorSlow" else 3
        self.n=len(r)
        self.register_buffer("lower",r[None,:,None])
        self.mass=nn.Linear(d,self.n+1)
        self.moment=nn.Linear(d,16*self.n)
        if k in ("FloorHead","FloorJoint"):
            self.moment=nn.Sequential(nn.Linear(d,d),nn.SiLU(),self.moment)
        if k=="FloorSoft":self.gain=nn.Linear(d,1)
        self.guide=True

    def forward(self,x):
        h,s,d=self.encode(x)
        direct=(self.out(h).gather(2,self.enc.undo[None].expand(len(x),-1,-1))*s).mean(1)
        old=direct.index_select(1,self.core)
        logits=self.mass(h).mean(1)
        weights=logits.softmax(1).unsqueeze(-1)
        z=self.moment(h).unflatten(-1,(self.n,16))@self.freq
        mask=self.align[None,:,None,:].expand(len(x),-1,self.n,-1)
        mode=(z.gather(-1,mask)*s.unsqueeze(2)).mean(1)
        if self.kind=="FloorBlind":mode=mode.mean(1,True).expand_as(mode)
        m=shell.unit(mode)
        penalty=.035 if self.kind=="FloorCold" else 0.
        a=choose(weights,self.lower,m,self.it,penalty)
        if self.kind=="FloorSoft":a=a*(.71*self.gain(h).mean(1)).clamp(-1.4,.69).exp()
        if self.kind=="FloorPlus":a=a*1.27
        if self.kind=="FloorMean":a=(weights[:,1:]*self.lower*m).sum(1)
        if self.kind=="FloorAux":a=old
        if self.kind=="FloorPrior":a=a*.8+old*.2
        if self.kind=="FloorJoint":a=a*.5+old*.5
        field=direct.index_copy(1,self.core,a)
        return field*d,(d,logits,weights,m,old,a)


def loss(p,y,q,net):
    d,logits,w,m,old,a=q
    g=y.index_select(1,net.core)/d.clamp_min(1.e-9)
    r=norm(g)
    target=r.gt(net.lower[...,0]).sum(-1)
    label=(target[:,None]==torch.arange(net.n+1,device=g.device)[None,:]).float()
    ce=-(label*logits.log_softmax(1)).sum(1)
    u=g/r
    error=(m-u[:,None]).square().mean(-1)
    hit=(label[:,1:]*error).sum(1)
    marginal=(w[:,1:]*m).sum(1)
    aim=(marginal-u*(1.-label[:,:1])).square().mean()
    aux=.085*ce.mean()+.5*hit.mean()+.15*aim
    scale=(.1 if net.kind=="FloorTrim"else .33)+d
    main=losses.fit_loss(p/scale,y/scale,(torch.ones_like(d),),net)
    side=losses.rms((old-g)*d/scale).mean()
    if net.kind=="FloorSample":main=main*0.
    if net.kind=="FloorTilt":aux=aux*.25
    if net.kind=="FloorZero":aux=aux*0.
    return main+aux+.19*side


def check():
    from . import source
    torch.manual_seed(355753)
    torch.set_num_threads(1)
    w=torch.randn(128,10,1,dtype=torch.double).softmax(1)
    r=2.**torch.arange(-4.,2.6,.75,dtype=torch.double)[None,:,None]
    raw=torch.randn(128,9,3,16,dtype=torch.double)
    u=raw/norm(raw)
    m=u.mean(2)
    length=r.unsqueeze(2)*(1.+torch.rand_like(u[...,:1])*.68)
    v=length*u
    a=[choose(w,r,m,s)for s in range(10)]
    val=[score(w,r,m,p)for p in a]
    assert all((b>=x-1.e-11).all()for x,b in zip(val,val[1:]))
    gain=(w[:,1:]*(length-norm(v-a[-1][:,None,None])).mean(2)).sum(1)-w[:,0]*norm(a[-1])
    assert (gain>=val[-1]-1.e-10).all()
    moving=(norm((w[:,1:]*m).sum(1))>w[:,0])
    assert torch.equal(a[-1].abs().amax(-1,True)>0,moving)
    assert not choose(w,r,m,extra=1.).count_nonzero()
    bank=source.make(None,None,None,None,"cpu",True)
    z=torch.cat([t[:1].flatten(0,1)for t in bank])
    x,y=z[:,:75],z[:,75:]*40.
    for k in TYPES:
        net=Reader(k,bank,64)
        p,q=net(x)
        obj=loss(p,y,q,net)
        assert torch.isfinite(obj)
        obj.backward()
        assert all(r.grad is not None and torch.isfinite(r.grad).all()for r in net.parameters()),k
        with torch.no_grad():
            b=Reader(k,None,64)
            b.load_state_dict(net.state_dict(),strict=True)
            torch.testing.assert_close(b(x[:1])[0],p[:1],atol=.00005,rtol=.0002)
            if k!="FloorNative":
                torch.testing.assert_close(b(x*.95+.18)[0],p*.95,atol=.0004,rtol=.001)
            assert not b(torch.zeros_like(x))[0].count_nonzero(),k
    print("checked",len(TYPES),"variants and",int(moving.sum()),"active cases")
