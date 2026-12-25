"""An observed-coordinate chart for hidden responses.

Use a continuum of admissible new readings instead of candidate
probabilities that can converge to a point mass. A chart has mandatory
axes indexed by the eight *potential* readings. For every past form an
invertible triangular map from their differences to a whitened vector.
The recently received values are its exact coordinates. A low-degree
vector-valued function extends that vector into the interior. No path
can infer a new inner-edge reading via a training shortcut in the past
encoder. Prediction is still conditional on a learned source law.
"""
import math
import torch
from torch import nn
from . import aperture as A,branch as B
from relay35 import chain,jets,martingale as M,dispersion as D
from reach33 import innovation as I
from continuum25 import channels as C


TYPES=("Chart","ChartFast","ChartWide","ChartFlat","ChartLoose","ChartDirect",
       "ChartMix","ChartMean","ChartPure","ChartLinear","ChartFull",
       "ChartNoLag","ChartNoFlow","ChartNoFit","ChartScale","ChartSparse",
       "ChartOne","ChartStatic","ChartExpert","ChartMulti","ChartBackward",
       "ChartNoAdapt","ChartField","ChartShift","ChartZero","ChartLow")
PILOT=("Chart","ChartPure","ChartFast","ChartLoose","ChartDirect",
       "ChartMix","ChartWide","ChartLinear","ChartNoFit","ChartFlat",
       "ChartScale","ChartBackward","ChartMean","ChartField","ChartZero",
       "ChartExpert","ChartNoFlow","ChartNoLag","ChartMulti","ChartNoAdapt")


def powers(z):
    # The map has no constant coefficient. Zero innovation always
    # gives the original forecast. Use pair products of opposite
    # flanks and adjacent stations to capture ambiguous sign reversals.
    u=z.unflatten(-1,(2,4))
    p=u[...,0,:]*u[...,1,:]
    q=u[...,::2]*u[...,1::2]
    return torch.cat([z,z.square(),p,q.flatten(-2)],-1)


def coords(h,mean,diag,lower):
    d=h-mean
    return d*diag+(lower@d.unsqueeze(-1)).squeeze(-1)


class Reader(chain.Reader):
    def __init__(self,k,data=None,width=None,rank=None):
        assert k in TYPES
        w=width or (512 if k=="ChartWide"else 288 if k=="ChartFast"else 384)
        n=rank or (224 if k=="ChartWide"else 96 if k in ("ChartFast","ChartLow")else 160)
        super().__init__("Cues",None,w)
        self.kind=k
        self.enc=I.Encode(data,k=="ChartFull")
        self.register_buffer("jet",jets.derivative())
        self.register_buffer("pool",jets.pooling())
        self.proj=nn.Linear(121,w,bias=False)
        self.register_buffer("mask",torch.ones(8,8).tril(-1))
        self.front=nn.Linear(w,80)
        self.count=n
        self.step=nn.Linear(24,n,bias=False)
        self.prices=nn.Linear(w,n*3)
        self.free=nn.Parameter(torch.randn(160,2*n)/math.sqrt(2*n))
        how=dict(ChartBackward="ApertureReverse",ChartShift="ApertureSwap")
        self.register_buffer("nodes",A.coordinates(how.get(k,"Aperture")))
        self.freq=nn.Parameter(D.directions(n))
        self.tail=k not in ("ChartPure","ChartZero","ChartLinear","ChartNoAdapt")
        if self.tail:
            self.angle_net=nn.Sequential(nn.Linear(w+24,w),nn.SiLU(),nn.Linear(w,2*n))
        self.register_buffer("reorient",torch.searchsorted(self.core,self.enc.undo.cpu().index_select(1,self.core)))
        self.predictor=nn.Sequential(nn.Linear(w+32,w//2),nn.SiLU(),nn.Linear(w//2,21))
        if k!="ChartFast":
            self.body=nn.Sequential(*list(self.body.children())[:-1],C.Unit(w),nn.LayerNorm(w))

    def parameters_before_reveal(self,x):
        k=self.kind
        f,obs,sign,t=self.enc(x)
        a,b=(f[...,84:168]@self.basis).chunk(2,-1)
        a,b=a.index_select(-1,self.pair),b.index_select(-1,self.pair)
        r,s=chain.cross(a,b)
        jet=jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        lag=torch.cat((r,s,.27*a),-1).clamp(-3.,3.)
        if k=="ChartNoFlow":jet=jet*0.
        if k=="ChartNoLag":lag=lag*0.
        h=self.body(self.read(f)+.6*self.extra(lag)+.42*self.proj(jet))
        mean,d,q=self.front(h).split((8,8,64),-1)
        diag=.055+nn.functional.softplus(.76+d)
        lower=q.reshape(len(x),4,8,8)*self.mask
        base=self.out(h)
        a,b,u=self.prices(h).chunk(3,-1)
        return h,mean,diag,lower,a,b,u,sign,t,obs,base

    def forward(self,x):
        k=self.kind
        h,mean,diag,lower,a,b,u,sign,t,obs,base=self.parameters_before_reveal(x)
        whiten=coords(obs,mean,diag,lower)
        nll=(.5*whiten.square()-diag.log()).mean((1,2))
        v=whiten if k in ("ChartMean","ChartNoFit")else whiten.detach()
        z=(v*.23).tanh()/.23
        if k=="ChartStatic":z=4.*(.25*obs).tanh()
        if k in ("ChartZero","ChartFull"):z=z*0.
        c=powers(z)
        if k=="ChartLinear":c=torch.cat((z,c[:,:,8:]*0.),-1)
        amp=self.step(c)
        if k=="ChartOne":amp=u*.18*amp
        else:amp=(.13+.96*u.sigmoid())*amp
        if k=="ChartFlat":
            a,b=.12+0.*a,.12+0.*b
        coeff=torch.cat((a*amp,b*amp),-1)
        wave=A.rays(self.nodes,self.freq,k)
        if k in ("ChartLoose","ChartDirect","ChartField"):
            wave=wave*0.+self.free
        elif k in ("ChartMix","ChartExpert","ChartMulti"):
            wave=wave+.5*self.free
        else:wave=wave+0.*self.free
        exact=coeff@wave.T
        update=exact
        if self.tail:
            # When innovation is zero, the correction is identically
            # zero even if every hidden unit has a bias.
            mod=self.angle_net(torch.cat((h,c),2))
            decoded=mod*torch.cat((amp,amp),2)
            if k=="ChartDirect":
                # Free residual with the same bottleneck. Offset removed
                # explicitly to keep the same imputation fixed point.
                decoded=mod-self.angle_net(torch.cat((h,0.*c),2))
                update=0.*exact
            update=update+decoded@wave.T
        cond=base+update
        if k=="ChartExpert":cond=base+update*.85
        def align(a):return B.align(a,self.enc.undo,sign)
        unit=t*40.
        primary=align(cond)
        prior=align(base)
        center=lambda v:v.index_select(2,self.core)
        feat=torch.cat((h.detach(),center(cond.detach()),center(update.detach())),2)
        score=self.predictor(feat)
        logits=score[:,:,16:].mean(1)
        vec=score[:,:,:16].gather(2,self.reorient[None].expand(len(x),-1,-1))*sign
        unitvec=vec.mean(1)
        unitvec=unitvec*torch.rsqrt(1.+unitvec.square().mean(-1,True))
        pred=primary.mean(1)*unit
        analytic=center(align(exact)).mean(1)*unit
        return pred,(unit,prior.mean(1)*unit,primary*unit[:,None],analytic,nll,
                     logits,unitvec,v)

def loss(p,y,q,net):
    k=net.kind
    scale,prior,view,linear,nll,stat,vec,v=q
    f=lambda a:a.index_select(-1,net.core)
    rms=I.rms
    err=rms(f(p-y),.00002)
    risk=rms(f(prior-y),.00002)
    ref=rms(f(y),.00002)
    cost=.6*(.01+rms(y)).rsqrt().clamp(.25,5.)+.4/scale.clamp_min(.05)
    if k=="ChartScale":cost=(.36+scale).reciprocal()
    total=err+.28*rms(p-y,.00004)+.10*rms(view-y[:,None],.0001).mean(1)
    aux=rms(f(prior-y)+linear,.00002)
    norm=rms(f(p),.00001)
    step=rms(f(p-prior),.00001)
    obs=(risk-err)/step
    hit=(ref-err)/norm
    tag=torch.cat((err<risk,err<ref,risk<ref),1).float()
    prob=nn.functional.binary_cross_entropy_with_logits(stat[:,:3],tag)
    value=torch.cat((obs,hit),1).detach().clamp(-1.,1.)
    orient=(vec-f(y)/rms(f(y))).square().mean()
    extra=(stat[:,3:]-value).square().mean()
    a=.075 if k not in ("ChartDirect","ChartZero")else 0.
    if k=="ChartMulti":a=.21
    if k=="ChartNoFit":nll=nll*0.
    return (cost*(total+.28*risk+a*aux)).mean()+.044*nll.mean()+.03*(prob+orient+extra)


def check():
    from relay35 import source
    torch.set_num_threads(1)
    torch.manual_seed(369197)
    bank=source.make(None,None,None,None,"cpu",True)
    z=torch.cat([u[:2].flatten(0,1)for u in bank])
    x,y=z[:,:75],z[:,75:]*40.
    for k in TYPES:
        m=Reader(k,bank,64,17)
        p,q=m(x)
        obj=loss(p,y,q,m)
        obj.backward()
        assert torch.isfinite(obj)
        for name,t in m.named_parameters():
            assert t.grad is not None and torch.isfinite(t.grad).all(),(k,name)
        with torch.no_grad():
            model=Reader(k,None,64,17)
            model.load_state_dict(m.state_dict(),strict=True)
            torch.testing.assert_close(model(x[:1])[0],p[:1],atol=1.e-5,rtol=.0003)
            if k=="ChartFull":continue
            a=m.parameters_before_reveal(x)
            x1=x.clone()
            x1[:,m.enc.probe[0]]+=.04
            b=m.parameters_before_reveal(x1)
            for j in range(len(a)):
                if j!=9:torch.testing.assert_close(a[j],b[j],atol=0.,rtol=0.)
            h,mean,diag,lower,*_=a
            L=lower+torch.diag_embed(diag)
            v=torch.randn_like(mean)
            u=torch.linalg.solve_triangular(L,v.unsqueeze(-1),upper=False).squeeze(-1)
            torch.testing.assert_close(coords(mean+u,mean,diag,lower),v,atol=5.e-6,rtol=1.e-4)
            # At the predicted new readings, all four views have to
            # agree to produce a common physical imputation. Test
            # each view by feeding its own imputed readings.
            if k!="ChartStatic":
                true=m.parameters_before_reveal
                m.parameters_before_reveal=lambda a:(*true(a)[:9],true(a)[1],true(a)[10])
                u,info=m(x)
                torch.testing.assert_close(u,info[1],atol=1.e-6,rtol=1.e-5)
    print("chart checks",len(TYPES))
