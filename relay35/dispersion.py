"""Learn one dispersion measure for the measured and interior increments.

A positive observation-conditioned spectrum defines a stationary
kernel on the entire array. Subsets are rows of one and the same
rotating feature map. Improve the fit to the exterior by conjugate
gradients before extrapolating the same coefficient vector. No
unlimited learned phase or readout is needed in the pure version.
"""
import math
import torch
from torch import nn
from . import chain,gauge,jets,losses
from inverse29.generators import grid


TYPES=("Dispersion","DispWide","DispSkip","DispDirect","DispFrozen","DispBig",
       "DispSwap","DispZero","DispBypass","DispSingle","DispDeep","DispBack",
       "DispNative","DispShort","DispRandom","DispMoment","DispBasis",
       "DispFree","DispLinear","DispHybrid","DispNoFit","DispResidual")
PILOT=("Dispersion","DispSkip","DispDirect","DispWide","DispFrozen",
       "DispSwap","DispSingle","DispBack","DispBig","DispNative","DispLinear",
       "DispShort","DispBypass","DispRandom","DispMoment","DispDeep","DispBasis",
       "DispFree","DispHybrid","DispNoFit","DispResidual","DispZero")


def scheme():
    v=torch.tensor(grid(chain.MODE))
    addr={tuple(t):i for i,t in enumerate(v[:75].tolist())}
    iq=[]
    for i,(x,y,t) in enumerate(v[:75].tolist()):
        if t<=-3 or (x,y,t-1)not in addr:continue
        iq.append((i,addr[x,y,t-1]))
    ix=torch.tensor(iq)
    p=torch.eye(84)
    pull=p[ix[:,0]]-p[ix[:,1]]
    nodes=v[ix[:,0]]
    assert pull.shape==(52,84) and (nodes[:,2]>=-2).all()
    return pull.T.contiguous(),nodes,v[75:235]


def directions(n):
    u=torch.quasirandom.SobolEngine(5,scramble=True,seed=3591721).draw(n)
    theta=2.*math.pi*u[:,0]
    k=.082+2.7*u[:,1]**1.38
    rate=.56+1.37*u[:,2]
    transport=k*(u[:,3]*2.-1.)*(.015+1.14*u[:,2]**2)
    omega=torch.where(u[:,4]<.46,k*rate,transport).clamp(-3.04,3.04)
    return torch.stack((k*theta.cos(),k*theta.sin(),-omega))


def rms2(x):
    return x.square().mean(-1,keepdim=True)


def rotate(nodes,k):
    phase=nodes@k
    return torch.cat((phase.cos(),phase.sin()),1)


def solve(d,h,z,w,lam,count):
    # h and z have the same columns, in the same order. CG solves
    # (H W H^T + lam I) alpha = d, then projects by Z W H^T.
    # Keep the residual in observation space. H and Z include 1/sqrt(n).
    r=d
    a=torch.zeros_like(d)
    u=r
    e=rms2(r)
    for _ in range(count):
        b=(u@h)*w
        update=b@h.T+lam*u
        step=e/(u*update).mean(-1,True).clamp_min(1.e-8)
        a=a+step*u
        r=r-step*update
        now=rms2(r)
        u=r+(now/e.clamp_min(1.e-8))*u
        e=now
    coef=(a@h)*w
    return coef@z.T,r,coef


class Reader(chain.Reader):
    def __init__(self,k,data=None,width=None,n=None):
        assert k in TYPES
        d=width or (512 if k in ("DispWide","DispBig","DispHybrid")else 384)
        super().__init__("Cues",None,d)
        self.kind=k
        self.n=n=n or (384 if k=="DispBig"else 128 if k=="DispShort"else 192)
        self.steps=1 if k=="DispSingle"else 5 if k=="DispDeep"else 3
        if k=="DispNative":self.enc=chain.Lift(data,native=True)
        else:self.enc=gauge.Invariants("Clock",data)
        self.plus=k in ("DispSkip","DispResidual","DispHybrid","DispDirect","DispBypass")
        if not self.plus:del self.out
        pull,p,q=scheme()
        if k=="DispBack":q=q*torch.tensor([1.,1.,-1.])
        if k=="DispZero":q[:,2]=0.
        if k=="DispSwap":
            q=q[torch.randperm(len(q),generator=torch.Generator().manual_seed(3521))]
        self.register_buffer("take",pull)
        self.register_buffer("seen",p)
        self.register_buffer("want",q)
        v=directions(n)
        if k=="DispRandom":
            v=torch.randn(v.shape,generator=torch.Generator().manual_seed(35621))*1.36
        if k=="DispFrozen":self.register_buffer("frequency",v)
        else:self.frequency=nn.Parameter(v)
        self.register_buffer("jet",jets.derivative())
        self.register_buffer("pool",jets.pooling())
        self.cues=nn.Linear(n+121,d,bias=False)
        self.power=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,n+2))
        if k in ("DispBasis","DispFree","DispHybrid"):
            self.extra_mode=nn.Linear(d,2*n)

    def forward(self,x):
        k=self.kind
        f,_,s,t=self.enc(x)
        a,b=(f[...,84:168]@self.basis).chunk(2,-1)
        a=a.index_select(-1,self.pair)
        b=b.index_select(-1,self.pair)
        r,q=chain.cross(a,b)
        obs=torch.cat((r,q,.27*a),2).clamp(-3.,3.)
        p=torch.cat((self.seen,self.want),0)
        h,z=(rotate(p,self.frequency)*(self.n**-.5)).split((52,160))
        d=f[...,84:168]@self.take
        c=d@h
        energy=(c[...,:self.n].square()+c[...,self.n:].square()).log1p()
        flow=jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        cue=self.cues(torch.cat((energy,flow),-1))
        u=self.body(self.read(f)+self.extra(obs)*.6+cue*.42)
        score,noise,scale=torch.split(self.power(u),[self.n,1,1],-1)
        if k=="DispLinear":
            score=score*0.
            noise=noise*0.
            scale=scale*0.
        w=(score*1.35).softmax(-1)*self.n
        w=torch.cat((w,w),-1)
        reg=.047+2.5*(noise-.84).sigmoid()
        gain=1.95*(scale-.2).sigmoid()
        if k=="DispNoFit":
            coef=w*c*.18+reg*0.
            err=d-coef@h.T
            pred=coef@z.T
        else:
            pred,err,coef=solve(d,h,z,w,reg,self.steps)
        if k in ("DispBasis","DispFree","DispHybrid"):
            add=self.extra_mode(u)
            if k=="DispBasis":add=add*w.sqrt()
            pred=pred+add@z.T*.34
        pure=pred*gain
        field=pure
        if self.plus:
            beta=.25 if k=="DispResidual"else 1.
            if k=="DispDirect":beta=0.
            if k=="DispBypass":beta=-.5
            field=self.out(u)+beta*field
        def aligned(v):
            y=v.gather(2,self.enc.undo[None].expand(len(x),-1,-1))
            return (y*s).mean(1)
        amp=40.*t
        if k=="DispNative":amp=amp*(t>1.e-10)
        return aligned(field)*amp,(amp,aligned(pure)*amp,rms2(err))


def loss(p,y,q,net):
    d,base,e=q
    s=(.33+d).reciprocal()
    main=losses.fit_loss(p*s,y*s,(torch.ones_like(s),),net)
    if net.kind=="DispMoment":main=main+.04*e.mean()
    if net.kind in ("DispSkip","DispHybrid","DispResidual"):
        main=main+.12*losses.rms(((base-y)*s).index_select(1,net.core)).mean()
    return main


def check():
    from . import source
    torch.manual_seed(357098)
    torch.set_num_threads(1)
    v=directions(112).double()
    q,p,z=scheme()
    h=rotate(p.double(),v)/math.sqrt(112)
    c=rotate(z.double(),v)/math.sqrt(112)
    weight=torch.randn(18,1,112).double().softmax(-1)*112
    weight=torch.cat((weight,weight),-1)
    x=torch.randn(18,1,52).double()
    lam=1.7
    a,b,_=solve(x,h,c,weight,lam,9)
    exact=torch.linalg.solve((h*weight)@h.T+torch.eye(52,dtype=x.dtype)*lam,x.transpose(1,2)).transpose(1,2)
    expect=((exact@h)*weight)@c.T
    assert rms2(a-expect).mean().sqrt()<.001
    assert rms2(b).mean().sqrt()<.0015
    # Rotating the space and time origin does not change a stationary kernel.
    offset=torch.tensor([1.2,-2.1,.53],dtype=x.dtype)
    a0,_,_=solve(x,rotate(p.double()+offset,v)/math.sqrt(112),
                 rotate(z.double()+offset,v)/math.sqrt(112),weight,lam,9)
    torch.testing.assert_close(a0,a)
    bank=source.make(None,None,None,None,"cpu",True)
    xy=torch.cat([r[:1].flatten(0,1)for r in bank])
    x,y=xy[:,:75],xy[:,75:]*40.
    for k in TYPES:
        net=Reader(k,bank,64,48)
        p,w=net(x)
        obj=loss(p,y,w,net)
        obj.backward()
        assert torch.isfinite(obj)
        assert all(t.grad is not None and torch.isfinite(t.grad).all()for t in net.parameters()),k
        with torch.no_grad():
            m=Reader(k,None,64,48)
            m.load_state_dict(net.state_dict(),strict=True)
            torch.testing.assert_close(m(x[:1])[0],p[:1],atol=.00008,rtol=.0001)
            if k!="DispNative":
                torch.testing.assert_close(m(x*.95+.18)[0],p*.95,atol=.0005,rtol=.001)
            assert not m(torch.zeros_like(x))[0].count_nonzero()
    print("checked",len(TYPES),"variants")
