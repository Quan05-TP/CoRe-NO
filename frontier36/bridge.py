"""A common spectral bridge for asymmetric changes and exogenous motion.

Only scalar histories enter the call. Use the same vector of wave
numbers in a query-specific information update and a directional
response. Low amplitude on one side need not imply zero amplitude
inside. The posterior predictors and the prior fit share geometry.
"""
import torch
from torch import nn
from relay35 import chain,gauge,jets,losses,dispersion as D,robust as B


TYPES=("Relay","RelayBig","RelayNoFlow","RelayNoLag","RelayZero","RelayNoPrior",
       "RelayFrozen","RelayFlat","RelaySwap","RelayAux","RelaySignal","RelayFree",
       "RelayWide","RelayReverse","RelayBlind","RelayEnergy","RelayBare",
       "RelayCore","RelayOne","RelayCut","RelayNative",
       "RelayMoment","RelayPrior","RelayResidual","RelayNorm")
PILOT=("Relay","RelayBig","RelayAux","RelayNoFlow","RelayNoLag","RelayZero",
       "RelayFrozen","RelaySwap","RelayNoPrior","RelayFree","RelayReverse",
       "RelayBlind","RelayEnergy","RelayBare","RelayCore","RelayOne","RelayNative",
       "RelayMoment","RelayPrior","RelayResidual","RelayNorm","RelayCut")


def resolve(x,h,z,source,mobility,decay):
    # One signed residual per history location and one optimal line
    # step in the modal metric. Under exact arithmetic this cannot
    # increase the penalized data objective for this local update.
    residual=x-source@h.T
    g=residual@h
    direction=g*mobility
    r=direction@h.T
    gain=(direction*g).sum(-1,True).clamp_min(0.)
    den=r.square().sum(-1,True)+gain*decay
    step=gain/den.clamp_min(1.e-8)
    update=direction*step
    return (source+update)@z.T,source@z.T,residual,update


class Reader(chain.Reader):
    def __init__(self,k,data=None,width=None,n=None):
        assert k in TYPES
        w=width or (512 if k in ("RelayBig","RelayWide","RelayCore")else 384)
        n=n or (96 if k=="RelayOne"else 256 if k=="RelayWide"else 160)
        super().__init__("Cues",None,w)
        del self.out
        self.kind=k
        self.n=n
        if k=="RelayNative":self.enc=chain.Lift(data,native=True)
        else:self.enc=gauge.Invariants("Clock",data)
        pull,seen,want=D.scheme()
        if k=="RelaySwap":want=want[torch.randperm(len(want),generator=torch.Generator().manual_seed(363041))]
        if k=="RelayReverse":want=want*torch.tensor([1.,1.,-1.])
        self.register_buffer("take",pull)
        self.register_buffer("where",torch.cat((seen,want),0))
        v=D.directions(n)
        if k=="RelayFrozen":self.register_buffer("frequency",v)
        else:self.frequency=nn.Parameter(v)
        self.register_buffer("jet",jets.derivative())
        self.register_buffer("pool",jets.pooling())
        self.feat=nn.Linear(n+121,w,bias=False)
        self.infer=nn.Sequential(nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,n*3+1))
        self.post=nn.Linear(w,160)if k in ("RelayResidual","RelayAux","RelayFree","RelayCore")else None
        self.prices=nn.Linear(w,19)
        self.register_buffer("relocate",torch.searchsorted(self.core,self.enc.undo.cpu().index_select(1,self.core)))

    def forward(self,x):
        k,n=self.kind,self.n
        f,_,sign,t=self.enc(x)
        frame=f[...,84:168]
        a,b=(frame@self.basis).chunk(2,-1)
        a,b=a.index_select(2,self.pair),b.index_select(2,self.pair)
        v,w=chain.cross(a,b)
        lag=torch.cat([v,w,a*.27],2).clamp(-3.,3.)
        h,z=(D.rotate(self.where,self.frequency)*(n**-.5)).split((52,160))
        d=frame@self.take
        first,second=(d@h).chunk(2,-1)
        energy=(first.square()+second.square()).log1p()
        tensor=jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        if k=="RelayNoFlow":tensor=tensor*0.
        if k=="RelayNoLag":lag=lag*0.
        if k=="RelayBlind":energy=energy*0.
        hidden=self.body(self.read(f)+.6*self.extra(lag)+.42*self.feat(torch.cat((energy,tensor),2)))
        p,logits,delta=torch.split(self.infer(hidden),[n*2,n,1],-1)
        if k=="RelayFlat":logits=logits*0.
        power=(1.22*logits).softmax(-1)*n
        mass=torch.cat((power,power),2)
        source=.41*p if k=="RelayBare"else .41*p*(mass+.01).sqrt()
        if k=="RelayZero":source=0.*source
        if k=="RelayNoPrior":source=source*0.
        if k=="RelayEnergy":mass=mass*0.+1.
        decay=.035+3.*delta.sigmoid()
        field,initial,_,_=resolve(d,h,z,source,mass,decay)
        pure=field
        if k=="RelayPrior":field=initial+field*0.
        if k=="RelayCut":field=field*.25+initial*.75
        if self.post is not None:
            r=self.post(hidden)
            if k=="RelayFree":field=r+field*0.
            else:field=field+r*(.45 if k=="RelayAux"else 1.)
        def align(v):
            return (v.gather(2,self.enc.undo[None].expand(len(x),-1,-1))*sign).mean(1)
        y=align(field)
        fine=y.index_select(1,self.core)
        price=self.prices(hidden)
        stability,good,sharp=price[:,:,16:].mean(1).chunk(3,-1)
        vec=price[:,:,:16].gather(2,self.relocate[None].expand(len(x),-1,-1))
        moment=B.shell.unit((vec*sign).mean(1))
        # Signed lower-tail evidence and predicted improvement.
        if k in ("RelayMoment","RelayNorm"):
            cosine=(moment*fine).mean(1,True)/B.norm(fine)
            strength=(stability+cosine*4.).sigmoid()
            weight=strength*(1.08 if k!="RelayNorm"else 1.38)
            y=y.index_copy(1,self.core,fine*weight)
        unit=40.*t
        if k=="RelayNative":unit=unit*(t>1.e-10)
        return y*unit,(unit,align(pure)*unit,align(initial)*unit,moment,good,sharp,stability)


def loss(p,y,q,net):
    unit,base,initial,moment,prob,weight,rel=q
    s=(.33+unit).reciprocal()
    if net.kind=="RelayCut":s=(.12+unit).reciprocal()
    main=losses.fit_loss(p*s,y*s,(torch.ones_like(s),),net)
    k=net.kind
    target=y.index_select(1,net.core)
    center=p.index_select(1,net.core)
    n=B.norm(target)
    v=B.norm(center)
    gap=n-B.norm(center-target)
    win=(gap>0.).float().detach()
    label=(gap/(v+.0001)).detach()
    direction=(moment-target/n).square().mean()
    read=.018*nn.functional.binary_cross_entropy_with_logits(prob,win)
    read=read+.044*(weight-label).square().mean()+.025*(rel.tanh()-label).square().mean()
    reg=.12*direction+read
    if k in ("RelayNoPrior","RelayFree"):reg=reg*0.
    if k in ("RelayAux","RelayCore","RelayResidual"):
        reg=reg+.13*B.norm(((base-y)*s).index_select(1,net.core)).mean()
    return main+reg

def check():
    from relay35 import source
    torch.set_num_threads(1)
    torch.manual_seed(362511)
    h,z=torch.randn(24,88).double(),torch.randn(29,88).double()
    x=torch.randn(42,24).double()
    prior=torch.randn(42,88).double()
    w=torch.randn_like(prior).exp()
    decay=torch.rand(42,1).double()
    v,b,e,q=resolve(x,h,z,prior,w,decay)
    obj=(x-(prior+q)@h.T).square().sum(-1,True)+decay*(q.square()/w).sum(-1,True)
    assert (obj<=e.square().sum(-1,True)).all()
    torch.testing.assert_close(b,prior@z.T)
    torch.testing.assert_close(v,b+q@z.T)
    bank=source.make(None,None,None,None,"cpu",True)
    xy=torch.cat([r[:1].flatten(0,1)for r in bank])
    x,y=xy[:,:75],xy[:,75:]*40.
    for k in TYPES:
        m=Reader(k,bank,64,48)
        p,q=m(x)
        obj=loss(p,y,q,m)
        obj.backward()
        assert torch.isfinite(obj)
        assert all(t.grad is not None and torch.isfinite(t.grad).all()for t in m.parameters()),k
        with torch.no_grad():
            b=Reader(k,None,64,48)
            b.load_state_dict(m.state_dict(),strict=True)
            torch.testing.assert_close(b(x[:1])[0],p[:1],atol=.0001,rtol=.0001)
            if k!="RelayNative":
                torch.testing.assert_close(b(x*.95+.18)[0],p*.95,atol=.0005,rtol=.001)
            assert not b(torch.zeros_like(x))[0].count_nonzero()
    print("checked",len(TYPES),"variants")
