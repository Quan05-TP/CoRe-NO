"""A conditional law of magnitude and direction for the hidden increment.

Space is the central 4 by 4 in registered coordinates, with inner
product mean(a*b). Each center target determines its own energy shell
by comparison to the RMS change on the visible history. Bin labels are
only constructed inside the source objective. Forward uses neither a
target norm nor a system label. The conditional upper envelope of
distance is minimized by reweighted vector updates.
"""
import numpy as np
import torch
from torch import nn
from . import chain,gauge,jets,losses


TYPES=("Shell","ShellTrim","ShellBig","ShellRaw","ShellOdd","ShellPlain",
       "OneRadius","ShellDirect","ShellNative","NoTensor","NoSignal","NoBend",
       "Average","IgnoreShell","IgnoreMass","OneMove","OnlyLaw","NoGuide",
       "Point","Hybrid","FlatPrior","ShellSmall","WidePoint","ShellScale",
       "SelfShell","ShellDeep","ShellLocal","SparseShell","NoAngleShell")
PILOT=("Shell","ShellDirect","OneRadius","OnlyLaw","Average","ShellNative",
       "IgnoreShell","ShellBig","ShellOdd","Point","ShellRaw","Hybrid",
       "ShellTrim","NoTensor","NoSignal","NoGuide","ShellScale","OneMove",
       "ShellSmall","ShellDeep","NoAngleShell","WidePoint","SparseShell")


def rms(a,eps=1.e-12):
    return a.square().mean(-1,keepdim=True).clamp_min(eps).sqrt()


def optimize(w,r,m,steps=3,start=None,smooth=.018):
    # Upper envelope for each bin of the expected distance. The
    # unobserved within-bin spread is retained in the denominator.
    mu=m*r
    v=(r.square()*(1.-m.square().mean(-1,keepdim=True))).clamp_min(0.)
    a=(w*mu).sum(-2,keepdim=True)if start is None else start
    for _ in range(steps):
        risk=(mu-a).square().mean(-1,keepdim=True)+v
        h=w*torch.rsqrt(risk+smooth**2)
        a=(h*mu).sum(-2,keepdim=True)/h.sum(-2,keepdim=True).clamp_min(1.e-10)
    return a.squeeze(-2)


def unit(q):
    # A map onto the open unit ball including a finite gradient at zero.
    return q*torch.rsqrt(1.+q.square().mean(-1,keepdim=True))


def dct():
    a=np.arange(4)
    c=np.cos(a[:,None]*np.pi/4*(a[None]+.5))
    c/=np.linalg.norm(c,axis=1,keepdims=True)
    q=np.kron(c,c)
    np.testing.assert_allclose(q@q.T,np.eye(16),atol=1.e-12)
    return torch.tensor(q,dtype=torch.float32)


class Reader(chain.Reader):
    def __init__(self,k,data=None,width=None):
        assert k in TYPES
        guide=k not in ("ShellDirect","WidePoint","Point")
        w=width or (512 if k in ("WidePoint","ShellBig")else 256 if k=="ShellSmall"else 384)
        super().__init__("Cues",None,w)
        self.kind=k
        self.guide=guide
        self.angle=k not in ("NoAngleShell","Point")
        self.knot=1 if k=="OneRadius"else 7
        self.it=0 if k=="Average"else 1 if k=="OneMove"else 7 if k=="ShellDeep"else 3
        if k=="ShellNative":self.enc=chain.Lift(data,native=True)
        else:self.enc=gauge.Invariants("ClockOdd" if k=="ShellOdd"else "Clock",data)
        self.register_buffer("jet",jets.derivative())
        self.register_buffer("pool",jets.pooling())
        self.tensor=nn.Linear(121,w,bias=False)
        self.register_buffer("freq",dct())
        idx=self.enc.undo.cpu().index_select(-1,self.core)
        self.register_buffer("align",torch.searchsorted(self.core,idx))
        assert torch.equal(self.core[self.align],idx)
        if not guide:return
        z=2.**torch.arange(-4,3,dtype=torch.float32) if self.knot>1 else torch.tensor([.64])
        self.register_buffer("radii",z.view(1,-1,1))
        self.register_buffer("bounds",torch.sqrt(z[1:]*z[:-1]))
        self.law=nn.Linear(w,self.knot*18)
        if k in ("Hybrid","SelfShell"):
            self.head=nn.Linear(w,1)

    def encode(self,x):
        f,_,s,t=self.enc(x)
        v=self.read(f)
        frame=f[...,84:168]
        a,b=(frame@self.basis).chunk(2,-1)
        a=a.index_select(-1,self.pair)
        b=b.index_select(-1,self.pair)
        r,q=chain.cross(a,b)
        obs=torch.cat((r,q,.27*a),2).clamp(-3.,3.)
        if self.kind in ("ShellPlain","NoSignal"):obs=obs*0.
        jets1=jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        if self.kind in ("ShellPlain","NoTensor"):jets1=jets1*0.
        v=v+self.extra(obs)*.6+self.tensor(jets1)*.42
        if self.kind in ("ShellNative","FloorNative"):t=t*(t>1.e-10)
        return self.body(v),s,40.*t

    def decode_law(self,h,s):
        z=self.law(h).unflatten(-1,(self.knot,18))
        logit,scale=z[...,:1].mean(1),z[...,1:2].mean(1)
        mode=z[...,2:]
        if self.kind!="ShellLocal":
            mode=mode@self.freq
        mask=self.align[None,:,None,:].expand(len(h),-1,self.knot,-1)
        q=(mode.gather(-1,mask)*s.unsqueeze(2)).mean(1)
        if self.kind=="IgnoreShell":q=q.mean(1,keepdim=True).expand_as(q)
        m=unit(q)
        if self.kind=="IgnoreMass":logit=logit*0.
        w=logit.softmax(-2)
        span=3.45 if self.knot==1 else .90
        r=self.radii*(span*scale.tanh()).exp()
        if self.kind=="FlatPrior":r=self.radii+0.*r
        if self.kind=="SparseShell":w=(logit*1.40).softmax(-2)
        return logit,w,r,m

    def forward(self,x):
        h,s,d=self.encode(x)
        y=self.out(h).gather(2,self.enc.undo[None].expand(len(h),-1,-1))
        direct=(y*s).mean(1)
        if not self.guide:return direct*d,(d,)
        logit,w,r,m=self.decode_law(h,s)
        z=optimize(w,r,m,self.it)
        old=direct.index_select(1,self.core)
        if self.kind=="Hybrid":
            weight=self.head(h).mean(1).sigmoid()
            z=weight*z+(1.-weight)*old
        elif self.kind=="SelfShell":
            z=z*(self.head(h).mean(1)*.65).clamp(-1.4,.69).exp()
        if self.kind=="ShellRaw":z=old
        # Use index_copy, avoiding lossy mixed-precision reconstructions
        # of the other sites in the multi-task training strip.
        field=direct.index_copy(1,self.core,z)
        return field*d,(d,logit,w,r,m,old,z)


def loss(p,y,q,net):
    d=q[0]
    k=net.kind
    a=.33+d
    if k=="ShellScale":a=d.clamp_min(.006)
    if k=="ShellTrim":a=.09+d
    main=losses.fit_loss(p/a,y/a,(torch.ones_like(a),),net)
    if not net.guide:return main
    _,logit,w,r,m,old,z=q
    g=y.index_select(1,net.core)/d.clamp_min(1.e-6)
    length=rms(g)
    label=(length>net.bounds[None,:]).sum(-1)
    mask=(torch.arange(net.knot,device=label.device)[None,:]==label[:,None]).float()
    ce=-(mask*logit.squeeze(-1).log_softmax(1)).sum(1)
    u=g/length
    direction=(m-u[:,None,:]).square().mean(-1)
    scale=(r.log()-length.log()[:,None,:]).squeeze(-1).clamp(-3.,3.)
    target=.074*ce+(mask*(.38*direction+.13*scale.square())).sum(1)
    if k=="NoGuide":target=target*0.
    aux=rms((old-g)*d/a).mean()
    if k=="OnlyLaw":main=main*0.
    if k=="NoBend":aux=aux*0.
    return main+target.mean()+.13*aux



def check():
    from . import source
    torch.manual_seed(350994)
    torch.set_num_threads(1)
    bank=source.make(None,None,None,None,"cpu",True)
    a=torch.cat([t[:1].flatten(0,1)for t in bank])
    x,y=a[:,:75],40.*a[:,75:]
    for k in TYPES:
        net=Reader(k,bank,64)
        p,q=net(x)
        err=loss(p,y,q,net)
        err.backward()
        assert torch.isfinite(err)
        assert all(v.grad is not None and torch.isfinite(v.grad).all()for v in net.parameters()),k
        with torch.no_grad():
            b=Reader(k,None,64)
            b.load_state_dict(net.state_dict(),strict=True)
            torch.testing.assert_close(b(x[:1])[0],p[:1],atol=.00005,rtol=.0002)
            if k!="ShellNative":
                torch.testing.assert_close(b(x*.95+.18)[0],p*.95,atol=.0004,rtol=.001)
            t=b(torch.zeros_like(x))[0]
            assert t.abs().max()==0.
    w=torch.randn(128,7,1).softmax(1).double()
    r=torch.randn_like(w).exp()
    m=unit(torch.randn(128,7,16).double())
    def f(a):
        return (w*(r*r-2.*r*(m*a[:,None]).mean(-1,True)+
                a.square().mean(-1,True)[:,None]+.018**2).sqrt()).sum(1)
    v=[f(optimize(w,r,m,s))for s in range(7)]
    assert all((u>=t-1.e-10).all()for u,t in zip(v,v[1:]))
    assert optimize(torch.cat([w,w],1)*.5,torch.cat([r,r],1),
                    torch.cat([m,-m],1)).abs().max()<1.e-10
    print("checked",len(TYPES),flush=True)
