"""Transport measured rates, with supervision on local changes of the input.

All quantities used at prediction time are functions of a single record.
Given a frozen context c, the output is linear in measured innovations.
The same map must predict the effect of the three independent signed
changes of an exterior trace in a training quartet. The context of the
map is estimated independently by each of those four instances.
"""
import numpy as np
import torch
from torch import nn
from . import practice as P, channels as C, secant as S, transit as T

NAMES=("Rate","Single","Signed","Large","Bare","Elastic","Static","Mixed",
       "Packet","NoPhase","NoBand","Wrong","Plain","NoTrace","NoLevel","Neutral",
       "Wide","RateRaw","Observer","Detail","Constrained","NoResidual","Frozen","Blend")


def contrasts(x):
    return S.contrasts(x)


def matrix(mode,device,kind):
    a=torch.tensor(S.changes(mode),device=device,dtype=torch.float64)
    # Exclude from spatial centering the (zero) entries of the
    # temporal difference map. Static exterior components are carried
    # solely by the context of the rate operator.
    b=torch.eye(75,device=device,dtype=a.dtype)-1./75.
    if kind=='RateRaw':
        return b
    if kind=='Mixed':
        return a+.06*b
    if kind=='Blend':
        return a+.25*b
    return a


def learn(data,mode,kind):
    from torch.linalg import eigh
    device=data[0].device
    a=matrix(mode,device,kind)
    moment=torch.zeros((3,75,75),device=device,dtype=torch.float64)
    n=0
    for u in data:
        for v in u[:65536].split(4096):
            x=v[:,:,:75].double()
            h=x-x.mean(-1,keepdim=True)
            t=x@a
            r=t-t.mean(1,keepdim=True)
            z=torch.stack((h,t,r)).flatten(1,2)
            moment.add_(z.transpose(1,2)@z)
            n+=z.shape[1]
    m=moment/n
    s,w=eigh(m)
    lam=.012 if kind!='Detail' else .0004
    ridge=s.mean(-1,keepdim=True).clamp_min(1.e-9)*lam
    u=(w*(s.clamp_min(0.)+ridge).rsqrt().unsqueeze(-2))@w.transpose(1,2)
    # Equalize the rate and contrast covariances for linear prediction.
    mix=.45 if kind!='Observer' else 1.
    M=m[1]/m[1].trace()*(1.-mix)+m[2]/m[2].trace()*mix
    l,V=eigh(M*m[1].trace())
    v=(V*(l.clamp_min(0.)+ridge[1]).rsqrt().unsqueeze(0))@V.T
    return torch.stack((u[0],a,v)).float()


def modes(bands=4):
    # Chart coordinates: distance, transverse DCT band, wall, time.
    b=T.basis()
    assert b.shape==(160,160)
    return torch.tensor(b.T.copy(),dtype=torch.float32)


class Transport(nn.Module):
    def __init__(self,scheme,mode,metric,d=448,k=768):
        super().__init__()
        self.scheme=scheme
        self.mode=mode
        self.register_buffer("basis",modes())
        self.register_buffer("white",metric)
        self.register_buffer("core",torch.from_numpy(P.I.CORE.copy()))
        self.register_buffer("bad",torch.tensor([3,0,4,1,2]))
        self.register_buffer("diff",torch.tensor(S.changes(mode),dtype=torch.float32))
        self.is_packet=scheme in ("Packet","NoPhase","NoBand","Wrong","Plain","Constrained")
        self.has_base=scheme in ("Elastic","Signed","Plain","Frozen")
        self.trunk=nn.Sequential(nn.Linear(240,d),*(C.Unit(d)for _ in range(4)),nn.LayerNorm(d))
        self.read=nn.Linear(75,k,bias=False)
        self.gates=nn.Sequential(nn.Linear(d,k),nn.SiLU(),nn.Linear(k,k*2))
        self.decode=nn.Linear(k,160,bias=False)
        if self.has_base:
            self.offset=nn.Sequential(nn.Linear(d,k),nn.SiLU(),nn.Linear(k,160))
        if self.is_packet:
            # Two bounded phase rates per transverse scale and wall.
            # One for shallow and one for deep propagation. The two
            # bands on either side of a gate exchange quadratures.
            self.step=nn.Linear(d,4*2*4)
        self.probe=nn.Sequential(nn.Linear(d+64,256),nn.SiLU(),nn.Linear(256,9))

    def inputs(self,x):
        m=x.mean(1,keepdim=True)
        h=x-m
        a=x@self.diff
        f=x[:,:8]-x[:,8:16]
        norm=lambda v,e:(v.square().mean(1,keepdim=True)+e).sqrt()
        u=norm(f,1.e-6)
        b=norm(a,1.e-6)
        s=norm(h,2.5e-5)
        high=h@self.white[0]
        level=torch.cat([2.*m,torch.tanh(8.*m-2.)],1)
        if self.scheme=="NoLevel":
            level=0.*level
        tail=torch.cat([torch.log(20.*s),torch.log(u/s),torch.log(b/s),torch.log(35.*b),u/s],1)
        if self.scheme=="Neutral":
            high=h/s
            tail=tail*0.
            level=level*0.
        return torch.cat([h/s,high,a/b,f/u,level,tail],1)

    def rotate(self,y,g):
        n,k=y.shape[:2]
        z=y.reshape(n,k,5,4,2,4)
        t=g.reshape(n,1,4,2,4)
        a,b,c,d=t.unbind(-1)
        rate=C.phase(.55*a)
        slow=C.phase(.55*b)
        if self.scheme=="NoPhase":
            rate=C.phase(0.*a)
            slow=C.phase(0.*b)
        # Shifts at depths 0, 1, 2, 3, 4 are successive compositions.
        # The DC and Nyquist channels are not rotated into each other.
        far=C.multiply(rate,rate)
        far3=C.multiply(far,slow)
        shift=torch.stack([C.phase(a*0.),rate,far,far3,C.multiply(far3,slow)],2)
        v=C.multiply(z[...,2:],shift)
        def mix(v,t):
            l,r=v[:,:, :,::2],v[:,:, :,1::2]
            u,w=t.unbind(-1)
            u,w=u[:, :,None,:,:,None],w[:,:,None,:,:,None]
            return torch.stack((u*l-w*r,w*l+u*r),4).flatten(3,4)
        if self.scheme=="NoBand":
            c=c*0.
            d=d*0.
        v=mix(v,C.phase(.45*c[:,:,::2]))
        v=mix(v.roll(1,3),C.phase(.45*d[:,:,1::2])).roll(-1,3)
        z=torch.cat([z[...,:2],v],-1)
        if self.scheme=="Wrong":
            z=z.index_select(2,self.bad)
        return z.reshape(n,k,160)@self.basis

    def action(self,x,w,g):
        sig=(x@self.white[1])@self.white[2]
        a=self.read(sig)*w[:,None]
        y=self.decode(a)
        if self.is_packet:
            y=self.rotate(y,g)
        return y

    def forward(self,x):
        h=self.trunk(self.inputs(x))
        a,b=self.gates(h).chunk(2,1)
        w=(a+.25)*torch.sigmoid(b)
        if self.scheme=="Static":
            w=w*0.+1.
        g=self.step(h)if self.is_packet else h[:,:32]*0.
        s=self.action(x[:,None],w,g).squeeze(1)
        y=s+self.offset(h)if self.has_base else s
        u=y.detach().index_select(1,self.core)
        v=s.detach().index_select(1,self.core)
        r=self.probe(torch.cat([h.detach(),u,u.abs(),v,v.abs()],1))
        return y,torch.cat([r,x,s,g,w],1)


def loss(p,y,q,model,pair=True):
    name=model.scheme
    u,x,s,g,w=q.split([9,75,160,32,q.shape[1]-276],1)
    base=C.objective(p,y,u[:,:6],model,pair=False)
    c=model.core
    # In addition to prediction contrasts, apply the operator held
    # fixed at each of four contexts to the three measured contrasts.
    dx=C.contrast(x)[:,1:]
    dy=C.contrast(y)[:,1:]
    n=len(dx)
    actual=C.contrast(p)[:,1:]
    def energy(z):
        a=z.reshape(3,-1,3,z.shape[-1])
        return a.square().mean((1,3))
    def one(z,v,idx,eps):
        if idx is not None:
            z=z.index_select(-1,idx)
            v=v.index_select(-1,idx)
        return energy(z-v)/energy(v).clamp_min(eps)
    def metric(z,v):
        return one(z,v,c,.0001)+.22*one(z,v,None,.0002)
    a=metric(actual,dy)
    cr=a.mean()
    # A detached probe for actual response, direction and contribution.
    def center(z):
        h=z.reshape(n,4,-1)
        return (h-h.mean(1,keepdim=True)).index_select(2,c).flatten(0,1)
    t=center(y)
    v=center(s)
    u0=center(p.detach())
    eff=(v-t).square().mean(1)
    power=t.square().mean(1)
    err=(u0-t).square().mean(1)
    events=torch.stack([err<power,(u0*t).sum(1)>0.,eff<power],1)
    probe=nn.functional.binary_cross_entropy_with_logits(u[:,6:9],events.float())
    wa,wb=.105,.065
    if name in ("NoTrace","Bare","Elastic"):
        wb=0.
    if name in ("Single","Bare"):
        wa=0.
    if name in ("Large","Constrained"):
        wa=.24
        wb=.16
    if name=="Observer":
        wa=.035
        wb=.18
    if name=="Wide":
        wa=.26
        wb=.04
    if name=="NoResidual":
        wa=.24
        wb=0.
    if name=="Signed":
        wb=.13
    total=base+wa*cr+.04*probe
    if name=="Frozen":
        context=(v-u0).square().mean(1)
        smooth=(context.reshape(3,-1).mean(1)/power.reshape(3,-1).mean(1).clamp_min(.0002)).mean()
        total=total+.14*smooth
    if wb:
        canonical=model.action(dx[:,None].expand(-1,4,-1,-1).reshape(-1,3,75),w,g)
        truth=dy[:,None].expand(-1,4,-1,-1)
        total=total+wb*metric(canonical.view_as(truth),truth).mean()
    return total


def smoke():
    torch.manual_seed(61004)
    torch.set_num_threads(1)
    data=[torch.randn(19,4,235)*.035 for _ in range(3)]
    data[2][:,:,:75]+=.5
    v=torch.cat(data).flatten(0,1)
    x,y=v[:,:75],v[:,75:]*40.
    for mode in P.I.MODES[:2]:
        z=P.I.sites()[P.I.arrays()[mode]]
        _,idx=np.unique(z[:,:2],axis=0,return_inverse=True)
        still=torch.randn(len(x),len(set(idx)))[:,idx]
        for kind in NAMES:
            net=Transport(kind,mode,learn(data,mode,kind))
            p,q=net(x)
            l=loss(p,y,q,net)
            l.backward()
            assert torch.isfinite(l)
            assert all(u.grad is not None and torch.isfinite(u.grad).all()for u in net.parameters())
            with torch.no_grad():
                if not net.has_base and kind not in ("RateRaw","Mixed","Blend"):
                    assert net(still)[0].abs().max()<1.e-5
                torch.testing.assert_close(net(x[:1])[0],p[:1],rtol=2.e-5,atol=2.e-5)
                u,x0,s,g,w=q.split([9,75,160,32,q.shape[1]-276],1)
                zz=torch.randn(len(x),2,75)*.02
                h=net.action(zz,w,g)
                t=net.action(zz.sum(1,keepdim=True),w,g)
                torch.testing.assert_close(h.sum(1),t[:,0],atol=2.e-5,rtol=3.e-5)
            print(mode,kind,float(l),sum(e.numel()for e in net.parameters()))
    print("passed")


if __name__=="__main__":
    smoke()
